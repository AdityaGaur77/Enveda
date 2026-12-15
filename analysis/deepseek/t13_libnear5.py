"""T13 part 5: the warm-regime gain-path measurement on the v69/web1208 bench (195 queries whose
truth IS in the shipped library) + validation of the reconstructed library_max against the
engine's own lib_max (work/out_v69-fair*/rank_rows.parquet).

Only library cosines are used; no neural score is recomputed. The v69 leak (V-model training) does
not touch this measurement.
"""
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
W = ROOT / 'analysis/deepseek/work'
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
from an_lib_build import load_part, notebook_nnet  # noqa

AD = ('[M+H]+', '[M-H]-')
PPM = 10.0


def fast_modcos(qm, qw, qprec, lm, lw, lprec):
    """Exact same greedy assignment as kaggle/p514-kz modified_cosine, vectorised."""
    if len(qm) == 0 or len(lm) == 0:
        return 0.0, 0
    I, J, W = [], [], []
    for delta in (0.0, qprec - lprec):
        t = qm - delta
        lo = np.searchsorted(lm, t - 0.0101, 'left')
        hi = np.searchsorted(lm, t + 0.0101, 'right')
        cnt = hi - lo
        if cnt.sum() == 0:
            continue
        ii = np.repeat(np.arange(len(qm)), cnt)
        jj = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
        I.append(ii)
        J.append(jj)
        W.append(qw[ii] * lw[jj])
    if not I:
        return 0.0, 0
    I = np.concatenate(I)
    J = np.concatenate(J)
    W = np.concatenate(W)
    order = np.argsort(-W, kind='stable')
    ul, ur = set(), set()
    total, m = 0.0, 0
    for k in order:
        i, j = int(I[k]), int(J[k])
        if i in ul or j in ur:
            continue
        ul.add(i)
        ur.add(j)
        total += float(W[k])
        m += 1
        if len(ul) == len(qm):
            break
    return total, m


def main():
    t0 = time.time()
    lib, st = load_part('train_full')
    ns = notebook_nnet()
    order, sprec = {}, {}
    for ad in AD:
        o = np.argsort(lib[ad]['prec'], kind='stable')
        order[ad] = o
        sprec[ad] = np.asarray(lib[ad]['prec'])[o]

    # --- validate the fast cosine against the notebook's on random pairs
    rng = np.random.default_rng(0)
    SP = pd.read_parquet(W / 'web1208_np_spectra.parquet')
    sp = SP[SP.adduct.isin(AD)]
    nchk, bad = 0, 0
    for _ in range(150):
        r = sp.iloc[int(rng.integers(len(sp)))]
        ad = str(r.adduct)
        L = lib[ad]
        gi = int(rng.integers(len(L['prec'])))
        s, e = int(L['ptr'][gi]), int(L['ptr'][gi + 1])
        le = (np.asarray(L['bins'][s:e], float) / 100.0, np.asarray(L['amp'][s:e], float), float(L['prec'][gi]))
        lt = (np.asarray(r.mzs, float), np.asarray(r.its, float), float(r.precursor_mz))
        c0, m0 = ns['modified_cosine'](le, lt)
        c1, m1 = fast_modcos(lt[0], lt[1], lt[2], le[0], le[1], le[2])
        nchk += 1
        if abs(float(c0) - c1) > 1e-9 or m0 != m1:
            bad += 1
            if bad <= 3:
                print('MISMATCH', ad, float(c0), c1, m0, m1)
    print('cosine validation pairs', nchk, 'mismatch', bad, flush=True)

    # --- truth key / engine lib_max
    q = pd.read_parquet(W / 'web1208_v69_q.parquet').set_index('key')
    rk = pd.concat([pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet').assign(shard=k)
                    for k in range(3)])
    rk['key'] = rk.key.astype(str)
    libmax_eng = rk.groupby('key').lib_max.max()
    # engine's list + truth rank
    cands = pd.read_parquet(W / 'web1208_v69_cands.parquet')

    rows = []
    for qk, g in sp.groupby(sp.key.astype(str)):
        if qk not in libmax_eng.index:
            continue
        best_c, best_ik, best_m = 0.0, '', 0
        nwin = 0
        for _, r in g.iterrows():
            ad = str(r.adduct)
            prec = float(r.precursor_mz)
            tol = prec * PPM * 1e-6
            a = np.searchsorted(sprec[ad], prec - tol, 'left')
            b = np.searchsorted(sprec[ad], prec + tol, 'right')
            gids = order[ad][a:b]
            nwin += len(gids)
            L = lib[ad]
            for gi in gids:
                gi = int(gi)
                s_, e_ = int(L['ptr'][gi]), int(L['ptr'][gi + 1])
                c, m = fast_modcos(np.asarray(r.mzs, float), np.asarray(r.its, float), prec,
                                   np.asarray(L['bins'][s_:e_], float) / 100.0,
                                   np.asarray(L['amp'][s_:e_], float), float(L['prec'][gi]))
                if c > best_c:
                    best_c, best_ik, best_m = float(c), str(L['ik'][gi]), int(m)
        rows.append(dict(qk=qk, my_libmax=round(best_c, 6), hit_ik=best_ik, hit_matches=best_m,
                         n_win=nwin, eng_libmax=round(float(libmax_eng.get(qk, np.nan)), 6),
                         hit_is_truth=int(best_ik == qk)))
    D = pd.DataFrame(rows)
    D['band'] = np.select([D.eng_libmax < 0.6, (D.eng_libmax >= 0.6) & (D.eng_libmax < 0.825),
                           D.eng_libmax >= 0.825], ['<0.6', '0.6-0.825', '>=0.825'], '?')
    print('queries scored', len(D), 'seconds', round(time.time() - t0, 1), flush=True)
    print('corr(my, engine) =', round(float(np.corrcoef(D.my_libmax, D.eng_libmax)[0, 1]), 4))
    print('median |diff|', round(float((D.my_libmax - D.eng_libmax).abs().median()), 4),
          'p90 |diff|', round(float((D.my_libmax - D.eng_libmax).abs().quantile(.9)), 4))
    print(D.groupby('band').agg(n=('qk', 'size'), hit_is_truth=('hit_is_truth', 'sum'),
                                my_med=('my_libmax', 'median'), eng_med=('eng_libmax', 'median')).to_string())
    # truth rank on the shipped list for the same band
    trank = cands[cands.is_truth == 1].groupby(cands.key.astype(str)).final_rank.min()
    D['trank'] = D.qk.map(trank).fillna(0).astype(int)
    print(D.groupby('band').agg(n=('qk', 'size'), leader_right=('trank', lambda s: int((s == 1).sum())),
                                present=('trank', lambda s: int((s > 0).sum())),
                                hit_is_truth=('hit_is_truth', 'sum')).to_string())
    print()
    print('band rows where hit_is_truth:', D[(D.band == '0.6-0.825') & (D.hit_is_truth == 1)].to_string())
    D.to_parquet(W / 't13_v69_libmax.parquet', index=False)
    band_tbl = D.groupby('band').agg(
        n=('qk', 'size'), hit_is_truth=('hit_is_truth', 'sum'),
        leader_right=('trank', lambda s: int((s == 1).sum())),
        present=('trank', lambda s: int((s > 0).sum()))).reset_index()
    out = dict(n=len(D),
               corr=round(float(np.corrcoef(D.my_libmax, D.eng_libmax)[0, 1]), 4),
               band=json.loads(band_tbl.to_json(orient='records')),
               cosine_validation=dict(pairs=nchk, mismatch=bad))
    (W / 't13_libnear5.json').write_text(json.dumps(out, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
