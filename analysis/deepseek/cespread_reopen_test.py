"""Job E: held-out re-score of the cespread gate (the #1 retest in reopen.md).

Reads the already-measured per-spectrum rows (analysis/deepseek/work/cespread_rows_K{3,6}.csv,
produced by cespread_measure.py from 18 truth-labelled rank_rows.parquet runs + real train
spectra) and answers the one question the ledger leaves open:

    if the gate is chosen on one half of the molecules, does it still pay on the other half?

Shards: 6 disjoint groups by a stable hash of the inchikey14 (no molecule appears in two shards).
Gate chosen on shards 0-2 (train), evaluated on shards 3-5 (held out). Bootstrap is clustered by
inchikey14 because a molecule can appear once per pipeline version (18 runs, 693 unique keys).

Leak-free: yes, with respect to the gate selection; the underlying rows come from
truth-labelled train runs and real train spectra (no hidden-test labels).

Writes analysis/deepseek/cespread_reopen.json.
"""
from __future__ import annotations

import io
import json
import os
import zlib

import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
WORK = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'cespread_reopen.json')

GATES = [(f, m) for f in (0.5, 0.55, 0.6, 2 / 3, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
         for m in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10)]


def load(k):
    df = pd.read_csv(os.path.join(WORK, f'cespread_rows_K{k}.csv'), dtype=str, keep_default_na=False)
    for c in ('s1', 's2'):
        df[c] = df[c].apply(lambda s: np.asarray(json.loads(s), float) if s.strip().startswith('[') else None)
    df['n1'] = pd.to_numeric(df['n1'], errors='coerce').fillna(0).astype(int)
    df['n2'] = pd.to_numeric(df['n2'], errors='coerce').fillna(0).astype(int)
    df = df[df['s1'].notna() & df['s2'].notna()].copy()
    df['shard'] = df['ik'].apply(lambda s: zlib.crc32(s.encode()) % 6)
    df['d'] = 0.5 * (df['n2'] - df['n1'])
    return df


def gate_mask(df, frac, margin, min_spec=1):
    ok = []
    for a, b in zip(df['s1'], df['s2']):
        if a is None or b is None or len(a) != len(b) or len(a) < min_spec:
            ok.append(False)
            continue
        share = float((b - a > margin).mean())
        # the deployed cell uses share >= 1.0 ("every spectrum"); the grid's other gates are strict >
        ok.append(bool(share >= frac - 1e-9 if frac >= 1.0 - 1e-9 else share > frac))
    return np.asarray(ok)


def stats(df, mask):
    f = df[mask]
    n = len(df)
    if not len(f):
        return dict(fires=0, fire_rate=0.0, d_mrr=0.0,
                    precision=None, harm=None, gain_if_all_right=None,
                    ci90=[0.0, 0.0], ci_above_zero=False, n_ik=0)
    r1t = (f['n1'] == 1).to_numpy()
    r2t = (f['n2'] == 1).to_numpy()
    d = f['d'].to_numpy()
    rng = np.random.default_rng(7)
    g = pd.Series(d).groupby(f['ik'].to_numpy()).sum()
    cnt = pd.Series(d).groupby(f['ik'].to_numpy()).size()
    boots = []
    idx = np.arange(len(g))
    for _ in range(4000):
        pick = rng.choice(idx, size=len(idx), replace=True)
        boots.append(float(g.to_numpy()[pick].sum() / cnt.to_numpy()[pick].sum()))
    lo, hi = float(np.percentile(boots, 5)), float(np.percentile(boots, 95))
    # perfect-precision ceiling at this fire count: every rank-2-is-truth fire swapped, no rank-1-is-truth fire
    oracle = float(r2t.sum() * 0.5 / n)
    return dict(fires=int(len(f)), fire_rate=round(len(f) / n, 4),
                d_mrr=round(float(d.sum() / n), 5),
                precision=round(float(r2t.mean()), 4),
                harm=round(float(r1t.mean()), 4),
                gain_if_all_right=round(oracle, 5),
                ci90=[round(lo, 5), round(hi, 5)],
                ci_above_zero=bool(lo > 0),
                n_ik=int(f['ik'].nunique()))


def main():
    res = {'gates': len(GATES), 'K': {}, 'meta': {}}
    for k in (3, 6):
        df = load(k)
        tr = df[df['shard'] <= 2]
        te = df[df['shard'] >= 3]
        res['meta'][f'K{k}'] = dict(
            rows=int(len(df)), unique_ik=int(df['ik'].nunique()),
            shard_rows={int(s): int((df['shard'] == s).sum()) for s in range(6)},
            base=dict(rank1=round(float((df['n1'] == 1).mean()), 4),
                      rank2=round(float((df['n2'] == 1).mean()), 4),
                      truth_in_1_2=round(float(((df['n1'] == 1) | (df['n2'] == 1)).mean()), 4)))
        grid = []
        for frac, margin in GATES:
            m = gate_mask(df, frac, margin)
            trm, tem = m[tr.index], m[te.index]
            if tem.sum() < 10:
                continue
            st_tr = stats(tr, trm)
            st_te = stats(te, tem)
            grid.append(dict(frac=round(frac, 3), margin=margin,
                             train=dict(fires=st_tr['fires'], d=st_tr['d_mrr']),
                             held=st_te))
        # the deployed gate: share >= 1.0, mean gap > 0.02, at least 3 usable spectra
        best = max(grid, key=lambda g: g['train']['d'])
        deployed = dict(frac=1.0, margin=0.02, min_spec=3,
                        train=stats(tr, gate_mask(tr, 1.0, 0.02, 3)),
                        held=stats(te, gate_mask(te, 1.0, 0.02, 3)),
                        pooled=stats(df, gate_mask(df, 1.0, 0.02, 3)))
        # the looser 2/3 gate (the rule the cell header's 3.7-5.6% figures actually describe)
        loose = dict(frac=round(2 / 3, 3), margin=0.02,
                     train=stats(tr, gate_mask(tr, 2 / 3, 0.02)),
                     held=stats(te, gate_mask(te, 2 / 3, 0.02)),
                     pooled=stats(df, gate_mask(df, 2 / 3, 0.02)))
        # majority gate (the literal rule the cell does NOT use)
        majority = dict(frac=0.5, margin=0.0,
                        train=stats(tr, gate_mask(tr, 0.5, 0.0)),
                        held=stats(te, gate_mask(te, 0.5, 0.0)),
                        pooled=stats(df, gate_mask(df, 0.5, 0.0)))
        # per-shard sign of the deployed gate
        m = gate_mask(df, 1.0, 0.02, 3)
        per = {}
        for s in range(6):
            sub = df[df['shard'] == s]
            per[int(s)] = stats(sub, m[sub.index])['d_mrr']
        res['K'][f'K{k}'] = dict(
            grid=sorted(grid, key=lambda g: -g['held']['d_mrr'])[:8],
            selected_on_train=dict(best, pooled=stats(df, gate_mask(df, best['frac'], best['margin']))),
            deployed_gate=deployed,
            loose_gate=loose,
            majority_gate=majority,
            deployed_per_shard=per,
            train_shards_positive=sum(1 for s in (0, 1, 2) if per[s] > 0),
            held_shards_positive=sum(1 for s in (3, 4, 5) if per[s] > 0))
        print(f'== K{k}: rows {len(df)} ik {df["ik"].nunique()}')
        print('  deployed(all,0.02,spec3)', json.dumps(deployed))
        print('  loose(2/3,0.02)', json.dumps(loose))
        print('  majority', json.dumps(majority))
        print('  selected-on-train', json.dumps(res['K'][f'K{k}']['selected_on_train']))
        print('  per-shard d', per, 'held+', res['K'][f'K{k}']['held_shards_positive'], '/3')
    with io.open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
