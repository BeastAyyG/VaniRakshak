"""Audit paired, locked-test VaniRakshak decisions. Standard library only.

Manifest columns: trial_id,condition,group_id,label,attack_id.
Scores columns: seed,trial_id,condition,score,predict_spoof.
Each manifest trial must cover all five conditions. Each scores file must cover
all three seeds for every manifest row. Verify the trial roster separately
against the frozen source manifest; missing whole trials cannot be inferred. Labels: bonafide/spoof. Decisions: 0 or 1, from the
model's separately dev-calibrated threshold. Score finiteness is checked;
this tool does not calibrate, compute EER, or implement the historical gate.
Pass --min-spoof-n per the signed protocol, not from observed test results.
"""
import argparse
import csv
import io
import json
import math
import sys
from collections import defaultdict

CONDITIONS = {"clean", "g711u", "g711a", "amrnb_12k2", "amrwb_12k65"}
NARROW = CONDITIONS - {"clean", "amrwb_12k65"}
SEEDS = {42, 43, 44}
MF = "trial_id,condition,group_id,label,attack_id"
SF = "seed,trial_id,condition,score,predict_spoof"

def records(f, header):
    rd = csv.DictReader(f)
    if rd.fieldnames != header.split(","):
        raise ValueError(f"Expected CSV header {header}")
    for row in rd:
        if None in row or any(v is None or v != v.strip() for v in row.values()):
            raise ValueError(f"Malformed CSV row {rd.line_num}")
        yield row

def audit(manifest, baseline, candidate, min_spoof_n):
    if min_spoof_n < 1:
        raise ValueError("min_spoof_n must be positive")
    trials = {}
    identity = {}
    for r in records(manifest, MF):
        trial, cond, group, label, attack = (r[k] for k in MF.split(","))
        key = (trial, cond)
        if not trial or not group or cond not in CONDITIONS or key in trials:
            raise ValueError(f"Invalid or duplicate trial: {key}")
        if label not in {"bonafide", "spoof"} or (label == "spoof" and not attack):
            raise ValueError(f"Invalid label or attack ID: {key}")
        item = (group, label, attack)
        if identity.setdefault(trial, item) != item:
            raise ValueError(f"Trial metadata changed across conditions: {trial}")
        trials[key] = item
    if not trials:
        raise ValueError("Empty locked manifest")
    # Score files can agree with a manifest that accidentally omits a row.
    # Check the full per-trial grid before deriving the expected score keys.
    for trial in identity:
        missing = sorted(cond for cond in CONDITIONS if (trial, cond) not in trials)
        if missing:
            raise ValueError(f"Incomplete condition grid for trial {trial}: {', '.join(missing)}")
    expected = {(seed, trial, cond) for seed in SEEDS for trial, cond in trials}
    def decisions(f):
        data = {}
        for r in records(f, SF):
            key = (int(r["seed"]), r["trial_id"], r["condition"])
            if key not in expected or key in data:
                raise ValueError(f"Unexpected or duplicate prediction: {key}")
            if not math.isfinite(float(r["score"])) or r["predict_spoof"] not in {"0", "1"}:
                raise ValueError(f"Invalid score or decision: {key}")
            data[key] = int(r["predict_spoof"])
        if expected != data.keys():
            raise ValueError(f"Missing {len(expected - data.keys())} predictions")
        return data
    a, b = decisions(baseline), decisions(candidate)
    cells = defaultdict(lambda: [0, 0, 0])
    for (seed, trial, cond), pa in a.items():
        pb = b[seed, trial, cond]
        _, label, attack = trials[trial, cond]
        if label == "bonafide" and cond != "clean":
            continue
        key = (seed, cond, label, attack if label == "spoof" else "")
        v = cells[key]
        v[0] += 1
        v[1] += pa if label == "bonafide" else 1-pa
        v[2] += pb if label == "bonafide" else 1-pb
    rows, by_seed = [], []
    for (seed, cond, label, attack), (n, ea, eb) in sorted(cells.items()):
        rows.append(dict(seed=seed, condition=cond, label=label, attack_id=attack,
                         n=n, baseline_errors=ea, candidate_errors=eb,
                         baseline_pct=100*ea/n, candidate_pct=100*eb/n,
                         delta_pp=100*(eb-ea)/n,
                         narrowband_eligible=cond in NARROW and label=="spoof" and n>=min_spoof_n))
    for seed in sorted(SEEDS):
        s = [r for r in rows if r["seed"] == seed]
        clean = [r for r in s if r["label"] == "bonafide"]
        nb = [r for r in s if r["narrowband_eligible"]]
        if len(clean) != 1 or {r["condition"] for r in nb} != NARROW:
            raise ValueError(f"Missing clean FRR or eligible narrow-band channels: seed {seed}")
        wa = max(nb, key=lambda r:r["baseline_pct"])
        wb = max(nb, key=lambda r:r["candidate_pct"])
        by_seed.append(dict(seed=seed, clean_frr=clean[0],
            baseline_worst_narrowband=wa, candidate_worst_narrowband=wb,
            worst_delta_pp=wb["candidate_pct"]-wa["baseline_pct"],
            candidate_pct_at_baseline_worst=wa["candidate_pct"]))
    return dict(min_spoof_n=min_spoof_n, trials=len(trials), by_seed=by_seed, cells=rows)

def self_test():
    m, a, b = [io.StringIO() for _ in range(3)]
    for f, header in zip((m,a,b), (MF,SF,SF)):
        f.write(header+"\n")
    for cond in sorted(CONDITIONS):
        for trial, label, attack in (("g","bonafide",""),("s","spoof","fixed")):
            m.write(f"{trial},{cond},group-{trial},{label},{attack}\n")
            for seed in sorted(SEEDS):
                a.write(f"{seed},{trial},{cond},0.5,0\n")
                b.write(f"{seed},{trial},{cond},0.9,{int(label=='spoof')}\n")
    raw = [f.getvalue() for f in (m,a,b)]
    result = audit(*(io.StringIO(s) for s in raw), 1)
    assert result["trials"] == 10
    assert len(result["cells"]) == 18
    assert all(x["worst_delta_pp"] == -100 and x["clean_frr"]["delta_pp"] == 0
               for x in result["by_seed"])
    for corrupt, reason in (
        ("\n".join(raw[2].splitlines()[:-1])+"\n", "Missing"),
        (raw[2].replace(",0.9,",",NaN,",1), "Invalid score"),
        (raw[2]+raw[2].splitlines()[1]+"\n", "duplicate"),
        (raw[2].replace("42,", "41,",1), "Unexpected"),
    ):
        try:
            audit(*(io.StringIO(s) for s in (*raw[:2],corrupt)), 1)
        except ValueError as e:
            assert reason in str(e), str(e)
        else:
            raise AssertionError(f"Accepted malformed input: {reason}")
    # A second attack remains eligible when the candidate’s worst attack row
    # is removed from the manifest and from both prediction exports.
    def without_g711u(text, prefix):
        return "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith(prefix))
    m2 = raw[0] + "".join(f"s2,{c},group-s2,spoof,control\n" for c in sorted(CONDITIONS))
    s2 = "".join(f"{k},s2,{c},0.1,1\n" for k in sorted(SEEDS) for c in sorted(CONDITIONS))
    candidate2 = raw[2].replace(",s,g711u,0.9,1", ",s,g711u,0.9,0")
    complete = (m2, raw[2] + s2, candidate2 + s2)
    full = audit(*(io.StringIO(s) for s in complete), 1)
    assert full["trials"] == 15
    assert all(x["candidate_worst_narrowband"]["condition"] == "g711u"
               and x["candidate_worst_narrowband"]["candidate_pct"] == 100
               for x in full["by_seed"])
    incomplete = (without_g711u(complete[0], "s,g711u,"),
                  *("".join(line for line in s.splitlines(keepends=True)
                             if ",s,g711u," not in line) for s in complete[1:]))
    try:
        audit(*(io.StringIO(s) for s in incomplete), 1)
    except ValueError as e:
        assert "Incomplete condition grid for trial s: g711u" in str(e), str(e)
    else:
        raise AssertionError("Accepted an incomplete locked grid")
    print("PASS: paired counts; invalid predictions and incomplete locked trial grids rejected")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for name in ("manifest","baseline","candidate"):
        p.add_argument("--"+name)
    p.add_argument("--min-spoof-n",type=int)
    x=p.parse_args()
    if x.self_test:
        self_test()
        return
    if not all((x.manifest,x.baseline,x.candidate,x.min_spoof_n)):
        p.error("all input paths and --min-spoof-n are required")
    try:
        with open(x.manifest, newline="", encoding="utf-8") as m, \
             open(x.baseline, newline="", encoding="utf-8") as a, \
             open(x.candidate, newline="", encoding="utf-8") as b:
            print(json.dumps(audit(m,a,b,x.min_spoof_n),indent=2,allow_nan=False))
    except (ValueError, OSError) as e:
        p.exit(2,f"Audit failed: {e}\n")

if __name__=="__main__":
    main()
