"""Paired group bootstrap for the head comparison.

Resampling unit: group_id (all conditions of a source family move together).
Seeds are paired by index and averaged, never pooled as independent samples.
For each resample the statistic is, over seeds,

  improvement = mean_seed( worst_narrowband_miss(baseline) - worst_narrowband_miss(candidate) )
  clean_frr_increase = mean_seed( clean_frr(candidate) - clean_frr(baseline) )

Rates are in percentage points. A cell whose resampled denominator is 0 is
"sparse". Policy: ``exclude`` drops that cell from the resample's maximum,
``skip_resample`` discards the whole resample, ``error`` raises.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .metrics import Cell, is_error

POLICIES = ("exclude", "skip_resample", "error")


class BootstrapError(ValueError):
    pass


def build_arrays(base: Sequence[Mapping[str, Any]], cand: Sequence[Mapping[str, Any]],
                 cells: Dict[Cell, Dict[str, Any]], seeds: Sequence[int]):
    """Per-group error/denominator matrices over (seed, cell) columns plus clean FRR columns."""
    elig = [c for c, v in cells.items() if v["eligible"]]
    if not elig:
        raise BootstrapError("no eligible narrowband cells")
    cols: List[Tuple[int, str, str]] = []  # (seed, condition, attack|'' for clean)
    for s in seeds:
        cols += [(s, c, a) for c, a in elig] + [(s, "clean", "")]
    index = {c: i for i, c in enumerate(cols)}
    groups = sorted({r["group_id"] for r in base})
    gi = {g: i for i, g in enumerate(groups)}
    shape = (len(groups), len(cols))
    n, ea, eb = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    cand_map = {(r["seed"], r["trial_id"], r["condition"]): r for r in cand}
    for r in base:
        if r["label"] == "bonafide":
            col = index.get((r["seed"], "clean", "")) if r["condition"] == "clean" else None
        else:
            col = index.get((r["seed"], r["condition"], r["attack_id"]))
        if col is None:
            continue
        other = cand_map.get((r["seed"], r["trial_id"], r["condition"]))
        if other is None:
            raise BootstrapError("candidate is missing a baseline trial; the comparison is not paired")
        g = gi[r["group_id"]]
        n[g, col] += 1
        ea[g, col] += is_error(r["label"], r["decision"])
        eb[g, col] += is_error(other["label"], other["decision"])
    return cols, n, ea, eb


def paired_group_bootstrap(base: Sequence[Mapping[str, Any]], cand: Sequence[Mapping[str, Any]],
                           cells: Dict[Cell, Dict[str, Any]], seeds: Sequence[int],
                           n_resamples: int = 10000, seed: int = 20260928,
                           sparse_policy: str = "exclude", interval: Tuple[float, float] = (2.5, 97.5),
                           chunk: int = 250) -> Dict[str, Any]:
    if sparse_policy not in POLICIES:
        raise BootstrapError(f"sparse_policy must be one of {POLICIES}")
    if n_resamples < 1:
        raise BootstrapError("n_resamples must be positive")
    cols, n, ea, eb = build_arrays(base, cand, cells, seeds)
    G = n.shape[0]
    clean_cols = np.array([i for i, c in enumerate(cols) if c[1] == "clean"])
    seed_of = np.array([c[0] for c in cols])
    rng = np.random.default_rng(seed)
    p = np.full(G, 1.0 / G)

    def stats(wn, wa, wb):
        """wn/wa/wb: (R, K) summed counts. Returns (improvement, clean_inc, valid mask, n_sparse)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            ra = np.where(wn > 0, wa / wn, np.nan) * 100
            rb = np.where(wn > 0, wb / wn, np.nan) * 100
        R = wn.shape[0]
        sparse = np.isnan(ra)
        imp = np.zeros(R)
        inc = np.zeros(R)
        valid = np.ones(R, dtype=bool)
        for s in seeds:
            nbcols = np.array([i for i, c in enumerate(cols) if c[0] == s and c[1] != "clean"])
            ccol = np.array([i for i, c in enumerate(cols) if c[0] == s and c[1] == "clean"])
            sub_sparse = sparse[:, nbcols]
            if sparse_policy == "error" and sub_sparse.any():
                raise BootstrapError("sparse cell in a resample (policy=error)")
            if sparse_policy == "skip_resample":
                valid &= ~sub_sparse.any(axis=1)
            a, b = ra[:, nbcols], rb[:, nbcols]
            all_sparse = sub_sparse.all(axis=1)
            valid &= ~all_sparse
            with np.errstate(all="ignore"):
                wa_, wb_ = np.nanmax(np.where(all_sparse[:, None], 0.0, a), axis=1), \
                    np.nanmax(np.where(all_sparse[:, None], 0.0, b), axis=1)
            clean_sparse = sparse[:, ccol[0]]
            if sparse_policy == "error" and clean_sparse.any():
                raise BootstrapError("sparse clean cell in a resample (policy=error)")
            valid &= ~clean_sparse
            imp += wa_ - wb_
            inc += np.nan_to_num(rb[:, ccol[0]] - ra[:, ccol[0]])
        return imp / len(seeds), inc / len(seeds), valid, int(sparse.sum())

    imps, incs, n_sparse, done = [], [], 0, 0
    while done < n_resamples:
        r = min(chunk, n_resamples - done)
        w = rng.multinomial(G, p, size=r).astype(np.float64)  # (r, G) group multiplicities
        imp, inc, valid, ns = stats(w @ n, w @ ea, w @ eb)
        imps.append(imp[valid])
        incs.append(inc[valid])
        n_sparse += ns
        done += r
    imp, inc = np.concatenate(imps), np.concatenate(incs)
    if imp.size == 0:
        raise BootstrapError("no valid resamples")
    # Point estimate on the original sample (multiplicity 1 for every group).
    p_imp, p_inc, p_valid, _ = stats(n.sum(0, keepdims=True), ea.sum(0, keepdims=True), eb.sum(0, keepdims=True))
    lo, hi = interval

    def ci(x):
        return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]

    return {
        "resampling_unit": "group_id", "n_groups": int(G), "n_resamples": int(n_resamples),
        "n_valid_resamples": int(imp.size), "seed": int(seed), "sparse_policy": sparse_policy,
        "n_sparse_cell_draws": n_sparse, "interval_percentiles": [lo, hi],
        "improvement_pp": {"point": float(p_imp[0]), "ci": ci(imp)},
        "clean_frr_increase_pp": {"point": float(p_inc[0]), "ci": ci(inc)},
    }
