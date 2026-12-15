"""Adapter: hard bench -> GLACIER bench format (glacier_bench2.score / panel_glacier.score_panel input).

Candidate set per molecule = top TOPK (20) of the hardbench production-like baseline order
  base = z(nn_ens) + 0.5 z(pop),  nn_ens = 0.5 z(nn) + 0.5 z(nn_ctrl)   (z within the capped list, ddof 0)
The truth is NOT forced in: it is in the set only if base already ranks it in the top 20.

One [M+H]+ spectrum per molecule (molecules without [M+H]+ get no GLACIER score, as in the pipeline's [M+H]+-only
GLACIER): prefer a merged-CE spectrum (>= 2 CE buckets in ce_ev, the timsTOF test format), then the most peaks.
plan_each predicts once per listed CE and merges; unknown CE -> SUM_CE (20/40/60) merged.

python analysis/hbglacier/make_bench.py
  -> work/hbglacier/cands_top20.parquet  (mid, pid, base, base_rank) and work/hbglacier/bench_gl.json
"""
import json
import sys

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
HB = f'{ROOT}/work/hardbench'
OUT = f'{ROOT}/work/hbglacier'
sys.path.insert(0, f'{ROOT}/analysis/hardbench')
import eval_baseline as eb  # noqa: E402

TOPK = 20


def ce_buckets(v):
    return {float(np.round(float(c) / 5.0) * 5.0) for c in (v if v is not None else [])}


def main():
    C = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'pid', 'smiles', 'nn', 'nn_ctrl', 'pop', 'is_truth'])
    zg = lambda col: C.groupby('mid')[col].transform(lambda v: (v - v.mean()) / (v.std(ddof=0) + 1e-9))
    C['nn_ens'] = 0.5 * zg('nn') + 0.5 * zg('nn_ctrl')                      # = train_rank.build_features
    C['base'] = C.groupby('mid', sort=False).apply(
        lambda g: pd.Series(eb.z(g.nn_ens.values) + 0.5 * eb.z(g['pop'].values), index=g.index)).reset_index(level=0, drop=True)
    C['base_rank'] = C.groupby('mid').base.rank(ascending=False, method='first').astype(int)
    T = C[C.base_rank <= TOPK].copy()
    T[['mid', 'pid', 'base', 'base_rank', 'is_truth']].to_parquet(f'{OUT}/cands_top20.parquet', index=False)
    print('molecules', T.mid.nunique(), 'rows', len(T), '| truth in top20', T.groupby('mid').is_truth.max().mean().round(4))

    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet')
    S = S[S.adduct == '[M+H]+'].copy()
    S['nce'] = S.ce_ev.apply(lambda v: len(ce_buckets(v)))
    S['npk'] = S.mz.apply(len)
    S['merged'] = (S.nce >= 2).astype(int)
    S = S.sort_values(['mid', 'merged', 'npk'], ascending=[True, False, False]).drop_duplicates('mid')
    bench = []
    for mid, g in T.sort_values(['mid', 'base_rank']).groupby('mid', sort=True):
        if mid not in S.mid.values:
            continue
        r = S[S.mid == mid].iloc[0]
        sp = dict(adduct='[M+H]+', mode='positive', mz=[float(x) for x in r.mz], it=[float(x) for x in r.it],
                  prec=float(r.prec), ce_ev=[float(x) for x in (r.ce_ev if r.ce_ev is not None else [])],
                  instrument=str(r.instrument), spec=int(r.spec))
        bench.append(dict(mid=mid, spectra=[sp], cands=[dict(smiles=s, pid=int(p)) for s, p in zip(g.smiles, g.pid)]))
    json.dump(bench, open(f'{OUT}/bench_gl.json', 'w'))
    nce = pd.Series([len(ce_buckets(b['spectra'][0]['ce_ev'])) for b in bench])
    print('GLACIER bench molecules', len(bench), '| CE buckets per spectrum', nce.value_counts().to_dict(),
          '| candidate rows', sum(len(b['cands']) for b in bench))


if __name__ == '__main__':
    main()
