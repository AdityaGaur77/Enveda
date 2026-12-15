"""Peak-dropout stability audit for the shipped v69-fair top-5 lists.

The scorer is the untrained CE-FPS CPU discriminator.  For mask j, the j-th
strongest peak of every query spectrum is zeroed, then all five shipped
candidates are scored from the resulting spectra.  Stability is the largest
competition rank (1 + number of strictly higher scores) across the three
masks.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/outside/codex3"))
from cascade_discriminator import score_candidate  # noqa: E402

PANEL = ROOT / "analysis/outside/rebuilt_queries"
SCORE_OUT = ROOT / "analysis/outside/codex6_scores.parquet"
RESULT_OUT = ROOT / "analysis/outside/codex6_results.json"


def md5_split(mid: str) -> int:
    return int(hashlib.md5(mid.encode()).hexdigest()[-2:], 16) % 2


def tie_rr(scores: np.ndarray, truth: int, k: int = 25) -> float:
    if truth < 0 or truth >= len(scores):
        return 0.0
    s = np.asarray(scores, dtype=float)
    v = float(s[truth])
    higher = int(np.sum(s > v + 1e-12))
    tied = int(np.sum(np.isclose(s, v, rtol=0.0, atol=1e-12)))
    if higher >= k:
        return 0.0
    last = min(k, higher + tied)
    return float(np.mean([1.0 / r for r in range(higher + 1, last + 1)]))


def bootstrap_ci(x: np.ndarray, seed: int = 6, n: int = 10000) -> list[float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(n, len(x)))
    means = x[ix].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def load_rows() -> pd.DataFrame:
    parts = []
    for fair in range(3):
        d = pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        d["fair"] = fair
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d.sort_values(["mid", "final_rank"], kind="stable")
    d = d.groupby("mid", sort=False, group_keys=False).head(5).copy()
    assert d.mid.nunique() == 234 and len(d) == 1170
    assert d.groupby("mid").is_truth.sum().le(1).all()
    return d


def spectrum_row(r) -> dict:
    ce = r.collision_energy_ev
    try:
        ce_arr = np.asarray(ce, dtype=float).ravel() if ce is not None else np.zeros(0)
    except (TypeError, ValueError):
        ce_arr = np.zeros(0)
    ce_arr = ce_arr[np.isfinite(ce_arr)]
    return {
        "mz": np.asarray(r.ms2_mzs, dtype=float),
        "it": np.asarray(r.ms2_normalized_intensities, dtype=float),
        "adduct": str(r.adduct),
        "mode": str(r.ionization_mode),
        "ce_ev": tuple(float(x) for x in ce_arr),
    }


def load_queries(mids: set[str]) -> dict[str, list[dict]]:
    q = pd.concat(
        [pd.read_parquet(PANEL / f"sim{k}_test.parquet") for k in range(6)],
        ignore_index=True,
    )
    q = q[q.molecule_id.isin(mids)]
    assert q.molecule_id.nunique() == 234
    return {
        str(mid): [spectrum_row(r) for r in g.itertuples(index=False)]
        for mid, g in q.groupby("molecule_id", sort=False)
    }


def masked_spectra(spectra: list[dict], which: int) -> list[dict]:
    out = []
    for s in spectra:
        it = np.asarray(s["it"], dtype=float).copy()
        mz = np.asarray(s["mz"], dtype=float)
        n = min(len(mz), len(it))
        if n:
            valid = np.isfinite(it[:n]) & (it[:n] > 0)
            ix = np.flatnonzero(valid)
            if which < len(ix):
                order = ix[np.argsort(-it[ix], kind="stable")]
                it[int(order[which])] = 0.0
        out.append(dict(s, mz=mz, it=it))
    return out


def competition_ranks(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    return 1 + np.sum(scores[None, :] > scores[:, None] + 1e-12, axis=1)


def score_one(item):
    mid, g, spectra = item
    smis = g.smiles.tolist()
    masked_scores = []
    for j in range(3):
        sp = masked_spectra(spectra, j)
        masked_scores.append(np.asarray([score_candidate(sp, smi) for smi in smis], dtype=float))
    masked_scores = np.asarray(masked_scores)
    ranks = np.asarray([competition_ranks(x) for x in masked_scores])
    stability = ranks.max(axis=0)
    return mid, masked_scores, ranks, stability


def evaluate(rows: pd.DataFrame, spectra: dict[str, list[dict]], workers: int = 4):
    groups = [(mid, g.reset_index(drop=True), spectra[mid]) for mid, g in rows.groupby("mid", sort=False)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        scored = list(ex.map(score_one, groups))
    elapsed = time.perf_counter() - t0

    by_mid = {mid: (scores, ranks, stability) for mid, scores, ranks, stability in scored}
    out_rows = []
    for mid, g in rows.groupby("mid", sort=False):
        scores, ranks, stability = by_mid[mid]
        for i, (_, r) in enumerate(g.iterrows()):
            out_rows.append({
                "mid": mid, "i": i, "final_rank": int(r.final_rank),
                "formula": str(r.formula), "is_truth": int(r.is_truth),
                "mask0": float(scores[0, i]), "mask1": float(scores[1, i]),
                "mask2": float(scores[2, i]), "stability": int(stability[i]),
                "r0": int(ranks[0, i]), "r1": int(ranks[1, i]), "r2": int(ranks[2, i]),
            })
    scored_df = pd.DataFrame(out_rows)
    scored_df.to_parquet(SCORE_OUT, index=False)

    recs = []
    fire_rows = []
    for mid, g in rows.groupby("mid", sort=False):
        g = g.reset_index(drop=True)
        truth = np.flatnonzero(g.is_truth.to_numpy(dtype=int) == 1)
        truth = int(truth[0]) if len(truth) else -1
        _, _, stability = by_mid[mid]
        fire = bool(
            len(g) >= 2
            and str(g.iloc[0].formula) == str(g.iloc[1].formula)
            and int(stability[0]) > 1
            and int(stability[1]) == 1
        )
        base_order = np.arange(len(g))
        new_order = base_order.copy()
        if fire:
            new_order[0], new_order[1] = new_order[1], new_order[0]
        base_pos = {int(v): i for i, v in enumerate(base_order)}
        new_pos = {int(v): i for i, v in enumerate(new_order)}
        base_scores = -np.asarray([base_pos[i] + 1 for i in range(len(g))], dtype=float)
        new_scores = -np.asarray([new_pos[i] + 1 for i in range(len(g))], dtype=float)
        recs.append((mid, truth, base_scores, new_scores, fire, int(stability[0]), int(stability[1])))
        fire_rows.append({
            "mid": mid, "fire": int(fire), "truth_rank": truth + 1 if truth >= 0 else 99,
            "rank1_stability": int(stability[0]), "rank2_stability": int(stability[1]),
            "same_formula": int(str(g.iloc[0].formula) == str(g.iloc[1].formula)),
        })

    fit = [r for r in recs if md5_split(r[0]) == 0]
    test = [r for r in recs if md5_split(r[0]) == 1]
    def arm(subset):
        delta = np.asarray([tie_rr(n, t) - tie_rr(b, t) for _, t, b, n, *_ in subset], dtype=float)
        return {
            "n": len(subset), "base_mrr25": float(np.mean([tie_rr(b, t) for _, t, b, n, *_ in subset])),
            "new_mrr25": float(np.mean([tie_rr(n, t) for _, t, b, n, *_ in subset])),
            "delta_mrr25": float(delta.mean()), "delta_ci95": bootstrap_ci(delta),
            "wins": int(np.sum(delta > 1e-12)), "losses": int(np.sum(delta < -1e-12)),
            "ties": int(np.sum(np.isclose(delta, 0.0, atol=1e-12, rtol=0.0))),
        }
    fires = pd.DataFrame(fire_rows)
    truth_rank2 = fires.truth_rank.eq(2)
    fire = fires.fire.eq(1)
    result = {
        "n_molecules": len(recs), "n_rows": len(rows),
        "split_counts": {"fit": len(fit), "test": len(test)},
        "rule": "swap shipped ranks 1 and 2 iff same formula, rank-1 stability > 1, rank-2 stability == 1",
        "masking": "for each of three masks, zero the j-th strongest positive-intensity peak in every query spectrum",
        "scorer": "CE-FPS from analysis/outside/codex3/cascade_discriminator.py; CPU; no truth/model memorisation",
        "runtime_seconds": float(elapsed), "workers": workers,
        "fit": arm(fit), "test": arm(test),
        "fires": {
            "all": int(fire.sum()), "fit": int(fires.loc[[md5_split(m) == 0 for m in fires.mid], "fire"].sum()),
            "test": int(fires.loc[[md5_split(m) == 1 for m in fires.mid], "fire"].sum()),
            "truth_rank2": int((fire & truth_rank2).sum()),
            "truth_rank2_rate_among_fires": float(truth_rank2[fire].mean()) if fire.any() else None,
            "truth_rank2_rate_all": float(truth_rank2.mean()),
            "truth_rank2_rate_nonfires": float(truth_rank2[~fire].mean()) if (~fire).any() else None,
        },
    }
    RESULT_OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    rows = load_rows()
    spectra = load_queries(set(rows.mid))
    result = evaluate(rows, spectra)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
