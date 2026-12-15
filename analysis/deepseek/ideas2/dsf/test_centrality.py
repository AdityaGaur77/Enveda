"""IDEAS2-DSF test: intra-pool structural centrality as a set-level prior.

Preregistration (written before the held-out test half was scored):
  Population : all 234 molecules of work/out_v69-fair{0,1,2}, shipped top-25 rows
               (sub_rank <= 25). Baseline = shipped order (1/sub_rank; 0 if the
               truth was cut before rank 25).
  Signal     : for candidate i in a molecule's list, c_i = mean Morgan-r2 Tanimoto
               to the other candidates of the same molecule's list (self excluded),
               computed from SMILES only. No spectrum, no truth, no GL/ICE, no
               library, no popularity. "Hub" compounds sit close to many rivals.
  Rule       : s_i = -sub_rank_i + lam * z(c_i) within molecule (lam=0 reproduces
               the shipped list exactly); rank by s desc, ties averaged. lam on the
               md5 fit half from [0, .1, .2, .3, .5, .8, 1.2, 2.0], max fit dMRR.
  Frozen test: chosen lam scored on the test half, 10k molecule bootstrap CI,
               rank-1 W/L vs baseline.
  Rank control: truth rank correlates with anything that won the ranker, so the
               signal check residualises centrality and truth on rank and reports
               the within-rank point-biserial correlation, plus conditional rates.
  Decision   : GO only if test-half CI lower bound > 0 AND rank-controlled signal > 0.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = "C:/Users/adity/Downloads/Enveda"
GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def tie_mrr(scores, is_truth):
    s = np.asarray(scores, float)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    t = np.where(np.asarray(is_truth) == 1)[0]
    return 0.0 if len(t) == 0 else 1.0 / ranks[t[0]]


def main():
    frames = [pd.read_parquet(f"{ROOT}/work/out_v69-fair{k}/rank_rows.parquet") for k in range(3)]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.sub_rank <= 25].copy()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = {}
    for s in df.smiles.unique():
        m = Chem.MolFromSmiles(s)
        fp[s] = gen.GetFingerprint(m) if m is not None else None

    recs = []
    for mid, g in df.groupby("mid"):
        g = g.sort_values("sub_rank")
        smis = g.smiles.tolist()
        fps = [fp[s] for s in smis]
        n = len(smis)
        form = g.formula.values
        cent = np.full(n, np.nan); cent_t3 = np.full(n, np.nan); cent_f = np.full(n, np.nan)
        for i in range(n):
            if fps[i] is None:
                continue
            sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
            mask = np.ones(n, bool); mask[i] = False
            v = sims[mask]; v = v[~np.isnan(v)]
            cent[i] = v.mean() if len(v) else np.nan
            cent_t3[i] = np.sort(v)[-3:].mean() if len(v) >= 3 else np.nan
            vf = sims[(form == form[i]) & mask]
            cent_f[i] = vf.mean() if len(vf) else np.nan
        for i, r in enumerate(g.itertuples()):
            recs.append(dict(mid=mid, half=half(mid), rk=int(r.sub_rank),
                             is_t=int(r.is_truth), cent=cent[i],
                             cent_t3=cent_t3[i], cent_f=cent_f[i]))
    R = pd.DataFrame(recs).dropna(subset=["cent"]).reset_index(drop=True)
    for col in ["cent_t3", "cent_f"]:
        R[col] = R.groupby("mid")[col].transform(
            lambda s: s.fillna(s.min() if s.notna().any() else 0.0))

    def z(s):
        s = np.asarray(s, float)
        return (s - s.mean()) / (s.std() + 1e-9)

    def base_mrr(g):
        t = g[g.is_t == 1]
        return 0.0 if len(t) == 0 else 1.0 / float(t["rk"].iloc[0])

    def arm_mrr(g, lam, col="cent"):
        s = -g["rk"].values.astype(float) + lam * z(g[col].values)
        return tie_mrr(s, g.is_t.values)

    mols = [g for _, g in R.groupby("mid")]
    base = np.array([base_mrr(g) for g in mols])
    bfit = np.mean([base_mrr(g) for g in mols if g.half.iloc[0] == "fit"])
    btest = np.mean([base_mrr(g) for g in mols if g.half.iloc[0] == "test"])
    print(f"molecules {len(mols)}  baseline MRR@25 {base.mean():.5f}  (fit {bfit:.5f} / test {btest:.5f})")
    print(f"truth outside top-25 (contribute 0): {sum(base_mrr(g)==0 for g in mols)}")

    res_c, res_t = [], []
    for g in mols:
        r = g["rk"].values.astype(float)
        A = np.c_[np.ones(len(r)), r]
        c = g.cent.values.astype(float); t = g.is_t.values.astype(float)
        res_c.append(c - A @ np.linalg.lstsq(A, c, rcond=None)[0])
        res_t.append(t - A @ np.linalg.lstsq(A, t, rcond=None)[0])
    rho = np.corrcoef(np.concatenate(res_c), np.concatenate(res_t))[0, 1]
    print(f"rank-controlled point-biserial(centrality, truth) = {rho:+.4f}")

    pair = []
    for g in mols:
        t = g[g.is_t == 1]; r1 = g[g["rk"] == 1]; r2 = g[g["rk"] == 2]
        if len(t) == 0 or len(r1) == 0:
            continue
        tr = int(t["rk"].iloc[0])
        rival = float(r1.cent.iloc[0]) if tr != 1 else (float(r2.cent.iloc[0]) if len(r2) else np.nan)
        pair.append((tr, float(t.cent.iloc[0]), rival))
    P = pd.DataFrame(pair, columns=["truth_rank", "ct", "cr"]).dropna()
    e = P[P.truth_rank == 2]; o = P[P.truth_rank == 1]
    print(f"rank-2-truth pairs n={len(e)}: truth more central than incumbent {np.mean(e.ct > e.cr):.3f}")
    print(f"rank-1-truth pairs n={len(o)}: rival (rank 2) more central than truth {np.mean(o.cr > o.ct):.3f}")

    fit = [g for g in mols if g.half.iloc[0] == "fit"]
    test = [g for g in mols if g.half.iloc[0] == "test"]
    grid = []
    for lam in GRID:
        dfit = np.mean([arm_mrr(g, lam) - base_mrr(g) for g in fit])
        dtest = np.mean([arm_mrr(g, lam) - base_mrr(g) for g in test])
        grid.append((lam, dfit, dtest))
        print(f"  lam {lam:4.2f}: fit dMRR {dfit:+.5f}   test dMRR {dtest:+.5f}")
    lam = max(grid, key=lambda t: (t[1], -t[0]))[0]
    print(f"FROZEN lam = {lam} (max fit dMRR)")

    d = np.array([arm_mrr(g, lam) - base_mrr(g) for g in test])
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    W = int(np.sum(d > 0)); L = int(np.sum(d < 0))
    print(f"TEST lam {lam}: dMRR {d.mean():+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]  W/L {W}/{L}  n={len(test)}")
    dall = np.array([arm_mrr(g, lam) - base_mrr(g) for g in mols])
    print(f"ALL  lam {lam}: dMRR {dall.mean():+.5f}  W/L {int(np.sum(dall>0))}/{int(np.sum(dall<0))}")

    for col, name in [("cent_t3", "mean-top3"), ("cent_f", "formula-group-only")]:
        dfit = np.mean([arm_mrr(g, lam, col) - base_mrr(g) for g in fit])
        dtest = np.mean([arm_mrr(g, lam, col) - base_mrr(g) for g in test])
        print(f"sensitivity {name:20s}: fit {dfit:+.5f}  test {dtest:+.5f}")

    # ---- pure 1<->2 swap form (the family the board has priced at ~2 %)
    def swap_d(g, margin):
        r1 = g[g["rk"] == 1]; r2 = g[g["rk"] == 2]; t = g[g.is_t == 1]
        if len(r1) == 0 or len(r2) == 0 or len(t) == 0:
            return 0.0, False
        fire = (float(r2.cent.iloc[0]) - float(r1.cent.iloc[0])) > margin
        if not fire:
            return 0.0, False
        tr = int(t["rk"].iloc[0])
        return (0.5 if tr == 2 else -0.5 if tr == 1 else 0.0), True

    swap_grid = []
    for m in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]:
        dfit, nd = 0.0, 0
        for g in fit:
            dd, f = swap_d(g, m); dfit += dd; nd += f
        dfit /= len(fit)
        swap_grid.append((m, dfit, nd))
        print(f"  swap margin {m:4.2f}: fit dMRR {dfit:+.5f}  fires {nd}")
    sm = max(swap_grid, key=lambda t: (t[1], -t[0]))[0]
    for name, sel in (("fit", fit), ("test", test)):
        d = np.array([swap_d(g, sm)[0] for g in sel])
        nf = sum(swap_d(g, sm)[1] for g in sel)
        rng2 = np.random.default_rng(0)
        boots = d[rng2.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
        print(f"  pure swap margin {sm:.2f} {name}: dMRR {d.mean():+.5f} "
              f"CI95 [{np.percentile(boots,2.5):+.5f}, {np.percentile(boots,97.5):+.5f}] fires {nf}")

    json.dump(dict(baseline=float(base.mean()), n=len(mols), frozen_lam=lam,
                   rank_controlled_rho=float(rho),
                   grid=[dict(lam=t[0], fit=float(t[1]), test=float(t[2])) for t in grid],
                   test=dict(dMRR=float(d.mean()), lo=float(lo), hi=float(hi), W=W, L=L)),
              open(f"{ROOT}/analysis/deepseek/ideas2/dsf/centrality_result.json", "w"), indent=1)
    print("saved centrality_result.json")


if __name__ == "__main__":
    main()
