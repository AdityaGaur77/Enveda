"""Price the frozen BR_TOP dehydration zero-OH rank-1/rank-2 swap.

Primary rule (fixed before scores): for a query with [M-H2O+H]+, [M-2H2O+H]+,
or [M-H2O-H]-, swap the first two sanpier-ordered candidates iff rank 1 has zero
[OX2H] matches and rank 2 has at least one. No donor threshold, no double-water
special case, no model agreement condition, no other rank touched.

Controls: md5 fit/test split; 200 independent score-jitter draws over a fixed noise
grid selected on fit; 500 within-list OH-permutation draws; paired bootstrap CIs.
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def oh_for_query(task):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    qk, smis = task
    pat = Chem.MolFromSmarts("[OX2H]")
    out = np.zeros(len(smis), dtype=np.int16)
    for i, smi in enumerate(smis):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            out[i] = len(mol.GetSubstructMatches(pat))
    return qk, out


def zscores(v):
    a = np.asarray(v, float)
    ok = np.isfinite(a)
    z = np.full(len(a), -1e6, float)
    if ok.sum() >= 2 and np.std(a[ok]) > 1e-12:
        z[ok] = (a[ok] - np.mean(a[ok])) / np.std(a[ok])
    elif ok.any():
        z[ok] = 0.0
    return z


def rr_for(order, scores, truth_i):
    """Official-style tie-averaged RR@25 for one truth in one ordered list."""
    order = np.asarray(order, int)
    pos = int(np.flatnonzero(order == truth_i)[0])
    sv = float(scores[truth_i])
    if not np.isfinite(sv):
        return (1.0 / (pos + 1)) if pos < 25 else 0.0
    tied = np.flatnonzero(np.asarray(scores, float)[order] == sv)
    # Restrict to the contiguous tie block containing the truth (all equal scores are contiguous after sorting).
    lo = pos
    while lo > 0 and float(scores[order[lo - 1]]) == sv:
        lo -= 1
    hi = pos + 1
    while hi < len(order) and float(scores[order[hi]]) == sv:
        hi += 1
    ranks = np.arange(lo + 1, hi + 1)
    vals = np.where(ranks <= 25, 1.0 / ranks, 0.0)
    return float(np.mean(vals))


def evaluate_one(scores, oh, truth_i):
    scores = np.asarray(scores, float)
    # Input keys are sorted by r5_build_pools; stable argsort therefore breaks exact ties by key.
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
    base_rr = rr_for(order, scores, truth_i)
    fire = bool(len(order) >= 2 and oh[order[0]] == 0 and oh[order[1]] > 0)
    arm_order = order.copy()
    if fire:
        arm_order[0], arm_order[1] = arm_order[1], arm_order[0]
    arm_rr = rr_for(arm_order, scores, truth_i)
    base_pos = int(np.flatnonzero(order == truth_i)[0]) + 1
    arm_pos = int(np.flatnonzero(arm_order == truth_i)[0]) + 1
    return base_rr, arm_rr, fire, base_pos, arm_pos, order


def ci_boot(delta, draws=5000, seed=0):
    d = np.asarray(delta, float)
    if not len(d):
        return [None, None]
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        vals[i] = np.mean(d[rng.integers(0, len(d), len(d))])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def aggregate(records, indices=None):
    if indices is not None:
        records = [records[i] for i in indices]
    if not records:
        return {}
    d = np.array([r["arm_rr"] - r["base_rr"] for r in records], float)
    fires = np.array([r["fire"] for r in records], bool)
    return dict(n=len(records), fires=int(fires.sum()),
                rescues=int(sum(r["base_pos"] == 2 and r["arm_pos"] == 1 for r in records)),
                breaks=int(sum(r["base_pos"] == 1 and r["arm_pos"] == 2 for r in records)),
                positive=int((d > 0).sum()), negative=int((d < 0).sum()),
                base_mrr=float(np.mean([r["base_rr"] for r in records])),
                arm_mrr=float(np.mean([r["arm_rr"] for r in records])),
                delta=float(np.mean(d)), rr_units=float(np.sum(d)),
                ci95=ci_boot(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--perm-draws", type=int, default=500)
    ap.add_argument("--oh-workers", type=int, default=8)
    ap.add_argument("--skip-controls", action="store_true")
    ap.add_argument("--scores", default="br_top_h2o_scores.pkl")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    q = pd.read_parquet(W / "br_top_h2o_queries.parquet").set_index("key", drop=False)
    score = pd.read_pickle(W / a.scores)
    oh_path = W / "br_top_h2o_oh.pkl"
    oh_map = pd.read_pickle(oh_path) if oh_path.exists() else {}
    tasks = []
    for r in score["rows"]:
        qk = str(r["qk"])
        if qk not in oh_map:
            tasks.append((qk, r["smiles"]))
    if tasks:
        with Pool(a.oh_workers) as pool:
            for i, (qk, oh) in enumerate(pool.imap_unordered(oh_for_query, tasks, chunksize=1), 1):
                oh_map[qk] = oh
                if i % 25 == 0:
                    pd.to_pickle(oh_map, oh_path)
                    print("OH", i, "/", len(tasks), flush=True)
        pd.to_pickle(oh_map, oh_path)

    data = []
    for r in score["rows"]:
        qk = str(r["qk"])
        keys = [str(k) for k in r["keys"]]
        if qk not in keys or qk not in oh_map:
            continue
        san = np.asarray(r["san"], float)
        z = zscores(san)
        oh = np.asarray(oh_map[qk], int)
        truth_i = keys.index(qk)
        if not np.isfinite(san[truth_i]):
            continue  # a missing truth score cannot define a valid baseline rank
        base_rr, arm_rr, fire, base_pos, arm_pos, order = evaluate_one(z, oh, truth_i)
        qr = q.loc[qk]
        rec = dict(qk=qk, half="fit" if int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2 == 0 else "test",
                   adduct=str(qr.adduct), has_double=bool(qr.has_double), ingest_libs=str(qr.ingest_libs),
                   n=len(keys), z=z, san=san, oh=oh, truth_i=truth_i,
                   base_rr=base_rr, arm_rr=arm_rr, fire=fire, base_pos=base_pos, arm_pos=arm_pos,
                   lead_key=keys[order[0]], chal_key=keys[order[1]] if len(order) > 1 else None,
                   lead_oh=int(oh[order[0]]), chal_oh=int(oh[order[1]]) if len(order) > 1 else None,
                   lead_smiles=str(r["smiles"][order[0]]), chal_smiles=str(r["smiles"][order[1]]) if len(order) > 1 else None)
        data.append(rec)
    assert data, "no score rows with truth in pool"
    fit_idx = [i for i, r in enumerate(data) if r["half"] == "fit"]
    test_idx = [i for i, r in enumerate(data) if r["half"] == "test"]
    out = dict(rule="dehydration query & OH(rank1)==0 & OH(rank2)>0 => swap ranks 1/2",
                   model="sanpier best_validation only; queries from its validation split; non-example TOF",
                   n_score_rows=len(score["rows"]), n_priced=len(data),
                   prevalence_np_examples=22 / 250,
                   all=aggregate(data), fit=aggregate(data, fit_idx), test=aggregate(data, test_idx))
    out["slices"] = {
        "single_only": aggregate(data, [i for i, r in enumerate(data) if not r["has_double"]]),
        "has_double": aggregate(data, [i for i, r in enumerate(data) if r["has_double"]]),
        "negative_water": aggregate(data, [i for i, r in enumerate(data) if "[M-H2O-H]-" in r["adduct"]]),
    }
    prevalence = 22 / 250
    out["hidden_extrapolation"] = dict(
        expected_fires_per_400=float(np.mean([r["fire"] for r in data]) * prevalence * 400),
        expected_delta=float(np.mean([r["arm_rr"] - r["base_rr"] for r in data]) * prevalence),
        note="Uses 22/250 NP-example dehydration prevalence only; examples were excluded from fitting and pricing.")

    if not a.skip_controls:
        rng = np.random.default_rng(1211)
        jit = []
        for draw in range(a.draws):
            per_lam = {}
            for lam in GRID:
                vals = []
                for r in data:
                    noisy = r["z"].copy()
                    finite = noisy > -1e5
                    noisy[finite] += rng.normal(0.0, lam, int(finite.sum()))
                    br, ar, fire, bp, ap, _ = evaluate_one(noisy, r["oh"], r["truth_i"])
                    vals.append((br, ar, fire))
                fit_mrr = float(np.mean([vals[i][1] for i in fit_idx]))
                per_lam[lam] = (fit_mrr, vals)
            best = max(GRID, key=lambda lam: per_lam[lam][0])
            vals = per_lam[best][1]
            jit.append(dict(draw=draw, lam=best, fit_arm_mrr=per_lam[best][0],
                            test_base_mrr=float(np.mean([vals[i][0] for i in test_idx])),
                            test_arm_mrr=float(np.mean([vals[i][1] for i in test_idx])),
                            test_delta=float(np.mean([vals[i][1] - vals[i][0] for i in test_idx])),
                            test_fires=int(sum(vals[i][2] for i in test_idx))))
            if (draw + 1) % 25 == 0:
                print("jitter", draw + 1, "/", a.draws, flush=True)
        jd = pd.DataFrame(jit)
        actual_test_arm = out["test"]["arm_mrr"]
        actual_test_delta = out["test"]["delta"]
        out["jitter"] = dict(n_draws=a.draws, grid=GRID,
                             lam_counts=jd.lam.value_counts().to_dict(),
                             test_arm_mrr_mean=float(jd.test_arm_mrr.mean()),
                             test_arm_mrr_p95=float(jd.test_arm_mrr.quantile(.95)),
                             test_delta_mean=float(jd.test_delta.mean()),
                             test_delta_p95=float(jd.test_delta.quantile(.95)),
                             actual_test_arm_mrr=actual_test_arm,
                             actual_test_delta=actual_test_delta,
                             beats_arm_p95=bool(actual_test_arm > jd.test_arm_mrr.quantile(.95)),
                             beats_delta_p95=bool(actual_test_delta > jd.test_delta.quantile(.95)),
                             p_arm_ge_actual=float((jd.test_arm_mrr >= actual_test_arm).mean()),
                             p_delta_ge_actual=float((jd.test_delta >= actual_test_delta).mean()),
                             draws=jit)

        # OH-label permutation: preserve each list's scores and OH histogram but destroy structure linkage.
        perm = []
        for draw in range(a.perm_draws):
            vals = []
            for r in data:
                perm_oh = r["oh"].copy()
                # Only the emitted 25 can affect the rule; permuting all candidates is equivalent and simpler.
                perm_oh = perm_oh[rng.permutation(len(perm_oh))]
                br, ar, fire, bp, ap, _ = evaluate_one(r["z"], perm_oh, r["truth_i"])
                vals.append((br, ar, fire))
            perm.append(dict(test_delta=float(np.mean([vals[i][1] - vals[i][0] for i in test_idx])),
                             test_fires=int(sum(vals[i][2] for i in test_idx))))
        pd0 = pd.DataFrame(perm)
        out["oh_permutation"] = dict(n_draws=a.perm_draws,
                                     test_delta_mean=float(pd0.test_delta.mean()),
                                     test_delta_p95=float(pd0.test_delta.quantile(.95)),
                                     actual_test_delta=actual_test_delta,
                                     beats_p95=bool(actual_test_delta > pd0.test_delta.quantile(.95)),
                                     p_ge_actual=float((pd0.test_delta >= actual_test_delta).mean()),
                                     mean_fires=float(pd0.test_fires.mean()))

    # Small serialisable per-query table; arrays stay out of JSON.
    public = [{k: v for k, v in r.items() if k not in {"z", "san", "oh", "truth_i"}} for r in data]
    pd.DataFrame(public).to_parquet(W / ("br_top_h2o_per_query" + a.tag + ".parquet"), index=False)
    json.dump(out, open(W / ("br_top_h2o_results" + a.tag + ".json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in {"jitter", "oh_permutation", "slices"}}, indent=1, default=str))
    print("slices", json.dumps(out["slices"], indent=1))
    if "jitter" in out:
        print("jitter", json.dumps({k: v for k, v in out["jitter"].items() if k != "draws"}, indent=1, default=str))
        print("OH permutation", json.dumps(out["oh_permutation"], indent=1, default=str))


if __name__ == "__main__":
    main()
