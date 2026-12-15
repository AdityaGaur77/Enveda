"""graft idea: FPNet as the cross-mass parent retriever (Enveda panel, 250 enveda-np-examples molecules).

FPNet A (fpnet_0.pt, never trained on the enveda-np-examples) predicts 10,226 fingerprint-bit logits z from the
spectra (engine recipe: mean of per-spectrum and per-polarity merged logits). Score of a pool structure with
fingerprint F = F . z (Bernoulli log-likelihood up to a constant). Parents = top K pool structures within +-WIN Da of
the query mass, at ANY mass in that window (the pipeline uses this score only inside the +-10 ppm window).
The truth row is excluded. Reference: oracle parents by Morgan Tanimoto.

Output work/graft/panel_parents_fpnet.parquet (mid = pool key of the truth, kid = pool row, modcos = score, psmiles,
pskey, tani_truth) + printed best-parent table.

fiora_venv python -I -X utf8 analysis/graft/fp_parents_panel.py [--k 40] [--win 300]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
CODE = f'{ROOT}/ext/ahmedberatozer__casmi26-v4b-models/code'
sys.path.insert(0, CODE)
import torch  # noqa: E402
from casmi import chem, fpnet  # noqa: E402
from casmi.spectra import merge_spectra  # noqa: E402

W = f'{ROOT}/work/cache'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
OUT = f'{ROOT}/work/graft'
NP_LIB = 9
CH = 8000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=40); ap.add_argument('--win', type=float, default=300.0)
    a = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    bank = fpnet.ModelBank([os.path.join(CODE, '..', 'fpnet_0.pt')], device='cpu')
    meta = pd.read_parquet(f'{W}/spec_meta.parquet')
    off = np.load(f'{W}/spec_off.npy'); smz = np.load(f'{W}/spec_mz.npy', mmap_mode='r'); sit = np.load(f'{W}/spec_it.npy', mmap_mode='r')
    st = pd.read_parquet(f'{W}/train_structs.parquet', columns=['sid', 'key'])
    pool = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['key', 'mass', 'smiles'])
    pmass = pool.mass.values; pkey = pool.key.values; psm = pool.smiles.values
    pfp = np.load(f'{POOL}/pool_fp.npy', mmap_mode='r')
    nbits = len(np.load(f'{POOL}/fp_bits.npy'))
    key2pid = dict(zip(pkey, np.arange(len(pool))))
    ce = meta.ce_mean.values
    Z, mids, target, tpid = [], [], [], []
    q = meta.index[meta.lib.values == NP_LIB].values
    for sid, grp in meta.loc[q].groupby('sid'):
        spectra = []
        for i in grp.index.values:
            x, y = off[i], off[i + 1]
            spectra.append(dict(mz=np.asarray(smz[x:y], np.float64), it=np.asarray(sit[x:y], np.float64),
                                mode=int(meta['mode'].values[i]), adduct=meta.adduct.values[i],
                                prec=float(meta.precursor_mz.values[i]), ce=float(ce[i]) if np.isfinite(ce[i]) else np.nan,
                                ce_n=int(meta.ce_n.values[i]) if meta.ce_n.values[i] > 0 else 1))
        items_s = []
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
            ok = np.isfinite(s['ce'])
            items_s.append(dict(mz=pm, it=pi, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']),
                                ce=s['ce'] if ok else 0.0, ce_known=1.0 if ok else 0.0, n_merged=min(s['ce_n'], 8),
                                mode=float(s['mode'])))
        items_m = []
        for md in (1, -1):
            g = [s for s in spectra if s['mode'] == md]
            if not g:
                continue
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in g])
            prec = float(np.median([s['prec'] for s in g]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in g if np.isfinite(s['ce'])]
            ads = [s['adduct'] for s in g]
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)),
                                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                                n_merged=min(sum(s['ce_n'] for s in g), 8), mode=float(md)))
        zs, _ = bank.logits_el(items_s)
        zm, _ = bank.logits_el(items_m)
        Z.append(0.5 * (zs.mean(0) + zm.mean(0)))
        k = st.key.values[sid]
        mids.append(k); target.append(float(np.nanmedian(meta.nm.values[grp.index.values]))); tpid.append(key2pid.get(k, -1))
    Z = np.stack(Z).astype(np.float32); target = np.array(target); tpid = np.array(tpid); nq = len(mids)
    np.save(f'{OUT}/panel_fpnet_z.npy', Z)
    print('queries', nq, 'truth in pool', int((tpid >= 0).sum()), f'{time.time() - t0:.0f}s', flush=True)
    MF = np.load(f'{OUT}/pool_morgan2048.npy', mmap_mode='r')
    TF = np.unpackbits(np.asarray(MF[np.maximum(tpid, 0)]), axis=1).astype(np.float32); tcnt = TF.sum(1)
    k = a.k
    bs = {t: np.full((nq, k), -np.inf, np.float32) for t in ('fp', 'or')}
    bi = {t: np.zeros((nq, k), np.int64) for t in ('fp', 'or')}
    for c0 in range(0, len(pool), CH):
        c1 = min(c0 + CH, len(pool))
        F = np.unpackbits(np.asarray(pfp[c0:c1]), axis=1)[:, :nbits].astype(np.float32)
        s_fp = F @ Z.T
        G = np.unpackbits(np.asarray(MF[c0:c1]), axis=1).astype(np.float32)
        inter = G @ TF.T
        s_or = inter / (G.sum(1, keepdims=True) + tcnt[None] - inter + 1e-9)
        bad = np.abs(pmass[c0:c1, None] - target[None]) > a.win
        for qi in np.where((tpid >= c0) & (tpid < c1))[0]:
            bad[tpid[qi] - c0, qi] = True
        s_fp[bad] = -np.inf; s_or[bad] = -np.inf
        for t, s in (('fp', s_fp), ('or', s_or)):
            kk = min(k, s.shape[0])
            part = np.argpartition(-s, kk - 1, axis=0)[:kk]
            cs = np.concatenate([bs[t], np.take_along_axis(s, part, 0).T], 1); ci = np.concatenate([bi[t], (part + c0).T], 1)
            o = np.argsort(-cs, 1)[:, :k]
            bs[t] = np.take_along_axis(cs, o, 1); bi[t] = np.take_along_axis(ci, o, 1)
        if (c0 // CH) % 15 == 0:
            print(f'pool {c1}/{len(pool)} {time.time() - t0:.0f}s', flush=True)
    for t, name in (('fp', 'panel_parents_fpnet'), ('or', 'panel_parents_oracle')):
        rows = []
        for qi in range(nq):
            for r in range(k):
                j = int(bi[t][qi, r])
                if not np.isfinite(bs[t][qi, r]):
                    continue
                g = np.unpackbits(np.asarray(MF[j])).astype(np.float32); it = float((g * TF[qi]).sum())
                rows.append((mids[qi], j, float(bs[t][qi, r]), psm[j], pkey[j], it / (g.sum() + tcnt[qi] - it + 1e-9),
                             float(pmass[j] - target[qi]), r + 1))
        R = pd.DataFrame(rows, columns=['mid', 'kid', 'modcos', 'psmiles', 'pskey', 'tani_truth', 'dmass', 'prank'])
        R.to_parquet(f'{OUT}/{name}.parquet')
        out = []
        for kk in (1, 3, 6, 10, 20, 40):
            tm = R[R.prank <= kk].groupby('mid').tani_truth.max().reindex(mids).fillna(0)
            out.append(f'k{kk}: med {tm.median():.2f} >=.5 {(tm >= .5).mean():.2f} >=.7 {(tm >= .7).mean():.2f}')
        print(name, '|', ' | '.join(out), '| same-mass share', round((R.dmass.abs() < 0.01).mean(), 3), flush=True)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
