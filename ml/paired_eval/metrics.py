"""Metrics on decisions: clean FRR, per-cell miss, worst narrowband miss.

All functions take outcome rows (dicts) whose ``decision`` the caller has
already recomputed from logits and the audited threshold.

  clean FRR            = genuine clean trials decided spoof / genuine clean trials
  spoof miss (a cell)  = spoof trials decided genuine / spoof trials, per
                         (head, seed, condition, attack)
  worst narrowband miss = max miss over eligible narrowband cells
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Tuple

Cell = Tuple[str, str]  # (condition, attack_id)


def is_error(label: str, decision: str) -> bool:
    return decision == "spoof" if label == "bonafide" else decision == "genuine"


def eligible_cells(roster_rows: Iterable[Mapping[str, Any]], narrowband: Iterable[str],
                   min_spoof_n: int, min_groups: int) -> Dict[Cell, Dict[str, Any]]:
    """Cell table from the frozen roster (never from predictions)."""
    nb = set(narrowband)
    n: Dict[Cell, int] = defaultdict(int)
    groups: Dict[Cell, set] = defaultdict(set)
    for r in roster_rows:
        if r["label"] == "spoof" and r["eligible"] and r["condition"] in nb:
            c = (r["condition"], r["attack_id"])
            n[c] += 1
            groups[c].add(r["group_id"])
    return {c: {"n": n[c], "groups": len(groups[c]),
                "eligible": n[c] >= min_spoof_n and len(groups[c]) >= min_groups}
            for c in sorted(n)}


def compute_metrics(rows: List[Mapping[str, Any]], cells: Dict[Cell, Dict[str, Any]],
                    narrowband: Iterable[str]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Per (head, seed) metrics. Rows must already be unique and complete."""
    nb = set(narrowband)
    acc: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in rows:
        key = (r["head_id"], int(r["seed"]))
        m = acc.setdefault(key, {"clean": [0, 0], "cells": defaultdict(lambda: [0, 0]),
                                 "bonafide_noisy": defaultdict(lambda: [0, 0])})
        err = is_error(r["label"], r["decision"])
        if r["label"] == "bonafide":
            tgt = m["clean"] if r["condition"] == "clean" else m["bonafide_noisy"][r["condition"]]
            tgt[0] += err
            tgt[1] += 1
        else:
            c = m["cells"][(r["condition"], r["attack_id"])]
            c[0] += err
            c[1] += 1
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for key, m in acc.items():
        table = {}
        for (cond, atk), (e, n) in sorted(m["cells"].items()):
            info = cells.get((cond, atk), {})
            table[f"{cond}|{atk}"] = {"errors": e, "n": n, "rate": e / n if n else None,
                                      "eligible": bool(info.get("eligible")) and cond in nb,
                                      "groups": info.get("groups")}
        elig = [(v["rate"], k) for k, v in table.items() if v["eligible"]]
        worst = max(elig) if elig else None
        ce, cn = m["clean"]
        out[key] = {
            "clean_frr": {"errors": ce, "n": cn, "rate": ce / cn if cn else None},
            "bonafide_noisy_frr": {c: {"errors": e, "n": n, "rate": e / n if n else None}
                                   for c, (e, n) in sorted(m["bonafide_noisy"].items())},
            "cells": table,
            "worst_narrowband": None if worst is None else {"cell": worst[1], "rate": worst[0]},
            "macro_narrowband_miss": (sum(r for r, _ in elig) / len(elig)) if elig else None,
        }
    return out
