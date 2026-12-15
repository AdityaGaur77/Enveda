"""Baselines on the hard bench (work/hardbench/bench_hard.parquet).

Scores (rank of the truth inside the capped window list, MRR@25, top-1/3):
  nn                 sanpier best_validation neural score
  nn_pop             z(nn) + 0.5 z(pop)                      (z within the molecule's list)
  eng                engine proxy z(nn over the whole window) + 0.15 pop (the order that built the cap)
  rr8                public RR8 LightGBM score alone (romanrozen 0.482 notebook)
  rr8_fused          deployed rule on the nn_pop order: within the leader's formula group,
                     z(-log position) + 1.0 z(rr8) re-orders the group's slots (no train-structure freeze: every
                     bench truth is a train structure, freezing would pin all truths)
Also: how often the truth's best rival (nn_pop) is a same-formula isomer; per stratum (np / tims) and by truth_in_cap.

python analysis/hardbench/eval_baseline.py
"""
import json
import math

import numpy as np
import pandas as pd

OUT = 'C:/Users/adity/Downloads/Enveda/work/hardbench'


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def truth_rank(score, y):
    t = score[y == 1][0]
    return 1 + int(np.sum(score > t))          # ties resolved in the truth's favour (rare with float scores)


def fused_rr8(g, base, alpha=1.0):
    """Deployed RR8 rail on the order given by `base`: returns a score vector reproducing the new order."""
    order = np.argsort(-base, kind='stable')
    n = len(order)
    form = g.formula.values
    lead_f = form[order[0]]
    grp = [i for i in order if form[i] == lead_f]
    new = list(order)
    if len(grp) >= 2:
        pos = {i: k for k, i in enumerate(order)}
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + alpha * z(g.rr8.values[grp])
        reo = [grp[j] for j in np.argsort(-fused, kind='stable')]
        for s, i in zip(slots, reo):
            new[s] = i
    sc = np.empty(n)
    sc[np.array(new)] = -np.arange(n)
    return sc


def per_mol(C):
    rows = []
    for mid, g in C.groupby('mid', sort=False):
        y = g.is_truth.values
        nn, pop = g.nn.values, g['pop'].values
        S = dict(nn=nn, nn_pop=z(nn) + 0.5 * z(pop), eng=g.eng.values, rr8=g.rr8.values, pop=pop,
                 frag_def=np.nan_to_num(g.frag_def.values, nan=-1))
        S['rr8_fused'] = fused_rr8(g, S['nn_pop'])
        if 'nn_ctrl' in g:
            ens = 0.5 * z(nn) + 0.5 * z(g.nn_ctrl.values)
            S['nn_ctrl'] = g.nn_ctrl.values
            S['nn_ens'] = ens
            S['ens_pop'] = z(ens) + 0.5 * z(pop)
            S['rr8_fused_ens'] = fused_rr8(g, S['ens_pop'])
        r = dict(mid=mid, n=len(g))
        for k, v in S.items():
            r[k] = truth_rank(v, y)
        b = S.get('ens_pop', S['nn_pop']).copy(); b[y == 1] = -np.inf
        top = int(np.argmax(b))
        r['rival_same_formula'] = int(g.formula_match_DIAG.values[top])
        r['rival_tani_truth'] = float(g.tani_truth_DIAG.values[top])
        r['n_same_formula'] = int(g.formula_match_DIAG.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def summ(R, cols, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    idx = rng.integers(0, len(R), size=(n_boot, len(R)))
    for c in cols:
        r = R[c].values
        rr = np.where(r <= 25, 1.0 / r, 0.0)
        bs = rr[idx].mean(1)
        out[c] = dict(MRR=round(rr.mean(), 4), MRR_ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                      top1=round(float((r == 1).mean()), 4), top3=round(float((r <= 3).mean()), 4))
    return out


def main():
    C = pd.read_parquet(f'{OUT}/bench_hard.parquet')
    M = pd.read_parquet(f'{OUT}/bench_hard_mols.parquet').set_index('mid')
    R = per_mol(C)
    R = R.join(M[['stratum', 'truth_win_rank', 'n_window', 'ingest_lib', 'truth_src']], on='mid')
    R['truth_in_cap'] = R.truth_win_rank <= 60
    R.to_parquet(f'{OUT}/baseline_ranks.parquet')
    cols = [c for c in ['nn', 'nn_ctrl', 'nn_ens', 'pop', 'nn_pop', 'ens_pop', 'eng', 'frag_def', 'rr8', 'rr8_fused',
                        'rr8_fused_ens'] if c in R]
    rep = {}
    for name, sel in [('np', R.stratum == 'np'), ('np_in_cap', (R.stratum == 'np') & R.truth_in_cap),
                      ('np_window>60', (R.stratum == 'np') & (R.n_window > 60)), ('tims', R.stratum == 'tims')]:
        g = R[sel]
        if not len(g):
            continue
        rep[name] = dict(n=int(len(g)), list_len_median=float(g.n.median()), window_median=float(g.n_window.median()),
                         truth_in_cap=round(float(g.truth_in_cap.mean()), 4),
                         rival_same_formula=round(float(g.rival_same_formula.mean()), 4),
                         rival_tani_truth_median=round(float(g.rival_tani_truth.median()), 3),
                         scores=summ(g, cols))
    json.dump(rep, open(f'{OUT}/baseline_report.json', 'w'), indent=1)
    for k, v in rep.items():
        print(f'=== {k}: n {v["n"]} | list median {v["list_len_median"]} | window median {v["window_median"]} | '
              f'truth kept by proxy cap {v["truth_in_cap"]} | best rival same formula {v["rival_same_formula"]} '
              f'(Tanimoto to truth median {v["rival_tani_truth_median"]})')
        for c, s in v['scores'].items():
            print(f'   {c:10s} MRR {s["MRR"]:.4f} {s["MRR_ci"]}  top1 {s["top1"]:.4f}  top3 {s["top3"]:.4f}')


if __name__ == '__main__':
    main()
