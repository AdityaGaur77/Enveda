"""Does the MIST head gain survive a stronger leader?

The 2026-11-22 hidden run (p492-mist) reordered 372 lists and changed 0 rank-1 answers at a ~0.92 sd
within-list log-likelihood gap, where the timsTOF harness (leader = LGBM OOF `A`) predicts 8.4 flips per 100.
Hypothesis: the harness's leader is weaker/less MIST-aligned than the deployed pipeline's leader, so the head
promotions exist only offline.

Test: keep the same 25 candidates and the same per-candidate log-likelihoods, but let the leader and the list
order come from `A_nnpop` (the neural-populated score in work/siteloc/baseline.parquet) instead of `A`.
If the promotion rate and the dMRR collapse, the head gain is an artefact of the weaker leader.

Also reports the two balance points the deployed cell used: the z(-log rank) + w z(ll) head-flip rate under each
leader definition.
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
NPZ = os.path.join(ROOT, 'work', 'frigid', 'mist_rerank_fair_rows.npz')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'mist1_nnpop.json')
NBOOT = 1500
RNG = np.random.default_rng(7)


def load():
    d = np.load(NPZ, allow_pickle=True)
    strata = np.asarray(d['strata'])
    rows = []
    for i in range(len(strata)):
        rows.append(dict(A=np.asarray(d[f'A_{i}'], float), t=np.asarray(d[f't_{i}'], bool),
                         ll=np.asarray(d[f'll_{i}'], float), s=str(strata[i])))
    return rows


def attach_nnpop(rows):
    import pandas as pd
    B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet', columns=['mid', 'A', 'A_nnpop', 'is_truth'])
    sig = {}
    for mid, g in B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid', sort=False):
        g = g.head(25)
        sig[tuple(np.round(g.A.values.astype(float), 9))] = g.A_nnpop.values.astype(float)
    miss = 0
    for q in rows:
        v = sig.get(tuple(np.round(q['A'].astype(float), 9)))
        if v is None or len(v) != len(q['A']) or not np.isfinite(v).all():
            q['A2'] = q['A'].copy(); miss += 1
        else:
            q['A2'] = v
    return miss


def permute(q, key):
    """Return a second row set whose list order is the key order, with a monotone A so order_of() is the identity."""
    o = np.argsort(-q[key], kind='stable')
    n = len(o)
    return dict(A=-np.arange(n, dtype=float), t=q['t'][o], ll=q['ll'][o], s=q['s'])


def order_of(q, key='A'):
    return np.argsort(-q[key], kind='stable')


def truth_rank(t, order):
    idx = np.flatnonzero(t[order])
    return 0 if len(idx) == 0 else int(idx[0]) + 1


def rr(r):
    return 0.0 if r == 0 else 1.0 / r


def rule_delta(q, margin, top, unit, key):
    order = order_of(q, key)
    leader = int(order[0])
    cand = [int(i) for i in order[:top] if q['ll'][i] > -1e8]
    if not cand:
        return 0.0, 0
    best = cand[int(np.argmax(q['ll'][cand]))]
    if best == leader:
        return 0.0, 0
    delta = q['ll'][best] - q['ll'][leader]
    if unit == 'z':
        ok = q['ll'] > -1e8
        delta = delta / (float(q['ll'][ok].std()) + 1e-9)
    if delta <= margin:
        return 0.0, 0
    new = [best] + [int(i) for i in order if int(i) != best]
    return rr(truth_rank(q['t'], np.asarray(new))) - rr(truth_rank(q['t'], order)), 1


def eval_rule(rows, margin, top, unit, key):
    d, fires, prec = [], [], []
    for q in rows:
        dd, f = rule_delta(q, margin, top, unit, key)
        d.append(dd)
        if f:
            fires.append(1)
            order = order_of(q, key)
            cand = [int(i) for i in order[:top] if q['ll'][i] > -1e8]
            b = cand[int(np.argmax(q['ll'][cand]))]
            prec.append(bool(q['t'][b]))
    d = np.asarray(d, float)
    n = len(d)
    bs = np.array([d[RNG.integers(0, n, n)].mean() for _ in range(NBOOT)])
    return dict(margin=margin, unit=unit, top=top, per100=round(100 * len(fires) / n, 2),
                promotions=len(fires), precision=round(float(np.mean(prec)), 3) if prec else None,
                d_mrr=round(float(d.mean()), 5),
                ci=[round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)])


def blend_flips(rows, w, key):
    flips = 0
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    for q in rows:
        if not (q['ll'] > -1e8).any():
            continue
        ll = np.maximum(q['ll'], q['ll'][q['ll'] > -1e8].min())
        base = order_of(q, key)
        sc = z(-np.log(np.arange(1, len(q['A']) + 1)).astype(float)) + w * z(ll)
        new = base[np.argsort(-sc[base], kind='stable')]
        flips += int(new[0] != base[0])
    return round(100 * flips / len(rows), 2)


def main():
    rows = load()
    miss = attach_nnpop(rows)
    rows_nn = [permute(q, 'A2') for q in rows]
    out = {'n_nnpop_missing': miss, 'strata': {}}
    for name, sub, sub_nn in (('tims', [q for q in rows if q['s'] == 'tims'],
                               [q for q in rows_nn if q['s'] == 'tims']),
                              ('np', [q for q in rows if q['s'] == 'np'],
                               [q for q in rows_nn if q['s'] == 'np'])):
        base = {'A': round(float(np.mean([rr(truth_rank(q['t'], order_of(q, 'A'))) for q in sub])), 4),
                'A_nnpop': round(float(np.mean([rr(truth_rank(q['t'], order_of(q, 'A'))) for q in sub_nn])), 4)}
        top1 = {'A': round(float(np.mean([bool(q['t'][order_of(q, 'A')[0]]) for q in sub])), 4),
                'A_nnpop': round(float(np.mean([bool(q['t'][order_of(q, 'A')[0]]) for q in sub_nn])), 4)}
        grid = {'A': {}, 'A_nnpop': {}}
        for key, ss in (('A', sub), ('A_nnpop', sub_nn)):
            grid[key] = {'nats': [eval_rule(ss, m, 5, 'nats', 'A') for m in (3, 5, 10, 20, 50)],
                         'z': [eval_rule(ss, m, 5, 'z', 'A') for m in (0.5, 0.75, 1.0, 1.5, 2.0)],
                         'blend_flips_per100': {str(w): blend_flips(ss, w, 'A') for w in (0.5, 0.75, 1.0)}}
        out['strata'][name] = dict(n=len(sub), base_mrr=base, base_top1=top1, grid=grid)
    json.dump(out, open(OUT, 'w'), indent=1)
    for name, s in out['strata'].items():
        print(f'== {name} n={s["n"]} base_mrr(A={s["base_mrr"]["A"]}, A_nnpop={s["base_mrr"]["A_nnpop"]}) '
              f'top1(A={s["base_top1"]["A"]}, A_nnpop={s["base_top1"]["A_nnpop"]})')
        for key, lab in (('A', 'LGBM  '), ('A_nnpop', 'nnpop ')):
            g = s['grid'][key]
            print(f'  leader={lab} blend w0.75 flips/100={g["blend_flips_per100"]["0.75"]}')
            for r in g['nats']:
                print(f'    {lab} nats m={r["margin"]:<4} /100={r["per100"]:<6} prec={r["precision"]} dMRR={r["d_mrr"]:+.5f} '
                      f'ci=[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}]')
            for r in g['z']:
                print(f'    {lab} z    m={r["margin"]:<4} /100={r["per100"]:<6} prec={r["precision"]} dMRR={r["d_mrr"]:+.5f} '
                      f'ci=[{r["ci"][0]:+.4f},{r["ci"][1]:+.4f}]')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
