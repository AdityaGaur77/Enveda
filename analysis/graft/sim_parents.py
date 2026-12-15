"""graft idea: parents from SIMULATED spectra. The GLACIER-simulated [M+H]+ spectra of ~326k COCONUT structures
(work/synth_ds/synthA_part_*, CE 20/40/60 merged per structure) are used as an analog-search library, so a parent no
longer needs a measured spectrum. Same search as siteloc/retrieve.py (binned fragment + neutral-loss prefilter, exact
modified cosine, best spectrum pair per structure, top K). The truth is excluded by its official key.

Outputs work/graft/simlib.npz (cache), work/graft/parents_sim.parquet (genrank parents schema + tani_truth).

fiora_venv python -I -X utf8 analysis/graft/sim_parents.py [--k 20] [--n 0]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
HB = f'{ROOT}/work/hardbench'
sys.path.insert(0, f'{ROOT}/analysis/siteloc')
import retrieve as RT  # noqa: E402  (prep, modcos, vecs, TOL, PRE)


def build_lib():
    f = f'{OUT}/simlib.npz'
    if os.path.exists(f):
        return np.load(f, allow_pickle=True)
    t0 = time.time()
    acc = {}
    for p in sorted(glob.glob(f'{ROOT}/work/synth_ds/synthA_part_*.parquet')):
        d = pd.read_parquet(p, columns=['smiles', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct'])
        d = d[d.adduct == '[M+H]+']
        for s, mz, it, pr in zip(d.smiles, d.ms2_mzs, d.ms2_normalized_intensities, d.precursor_mz):
            e = acc.get(s)
            if e is None:
                acc[s] = [float(pr), [np.asarray(mz, np.float64)], [np.asarray(it, np.float64)]]
            else:
                e[1].append(np.asarray(mz, np.float64)); e[2].append(np.asarray(it, np.float64))
        print(os.path.basename(p), len(acc), f'{time.time() - t0:.0f}s', flush=True)
    smi, prec, off, MZ, W = [], [], [0], [], []
    for s, (pr, mzl, itl) in acc.items():
        mz = np.round(np.concatenate(mzl), 3); it = np.concatenate(itl)
        u, inv = np.unique(mz, return_inverse=True)
        its = np.zeros(len(u)); np.add.at(its, inv, it)                 # merged-CE spectrum
        m, w = RT.prep(u, its, pr)
        if len(m) < 3:
            continue
        smi.append(s); prec.append(pr); MZ.append(m); W.append(w); off.append(off[-1] + len(m))
    np.savez(f, smiles=np.array(smi, dtype=object), prec=np.array(prec), off=np.array(off, np.int64),
             mz=np.concatenate(MZ), w=np.concatenate(W))
    print('sim library structures', len(smi), f'{time.time() - t0:.0f}s', flush=True)
    return np.load(f, allow_pickle=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=20); ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    L = build_lib()
    lsmi, lp, off, lmz, lw = L['smiles'], L['prec'], L['off'], L['mz'], L['w']
    CK = pd.read_parquet(f'{ROOT}/ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet',
                         columns=['smiles', 'official_key14'])
    k_of = dict(zip(CK.smiles, CK.official_key14))
    lkey = np.array([k_of.get(s, '') for s in lsmi], dtype=object)
    print('sim library', len(lsmi), 'with key', int((lkey != '').sum()), f'{time.time() - t0:.0f}s', flush=True)
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np']
    if a.n:
        M = M.sample(n=a.n, random_state=0)
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles'])
    pk, psm = P.key.values, P.smiles.values
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet', columns=['mid', 'spec', 'adduct', 'prec', 'mz', 'it'])
    S = S[S.mid.isin(set(M.mid)) & (S.adduct == '[M+H]+')]
    Q = []
    for mid, g in S.groupby('mid', sort=False):
        for r in g.sort_values('spec').head(3).itertuples():
            mz, w = RT.prep(r.mz, r.it, r.prec)
            if len(mz) >= 3:
                Q.append(dict(mid=mid, prec=r.prec, mz=mz, w=w))
    Q = pd.DataFrame(Q)
    print('query spectra', len(Q), 'mols', Q.mid.nunique(), 'of', len(M), flush=True)
    truth = M.set_index('mid')
    mzl = [lmz[off[i]:off[i + 1]] for i in range(len(lsmi))]; wl = [lw[off[i]:off[i + 1]] for i in range(len(lsmi))]
    LF, LN = RT.vecs(mzl, wl, lp)
    LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
    QF, QN = RT.vecs(list(Q.mz), list(Q.w), Q.prec.values)
    res = []
    for c0 in range(0, len(Q), 32):
        sl = slice(c0, min(c0 + 32, len(Q)))
        Sc = (QF[sl] @ LFt).toarray() + (QN[sl] @ LNt).toarray()
        for qi in range(sl.start, sl.stop):
            q = Q.iloc[qi]; s = Sc[qi - sl.start]
            tks = {truth.at[q.mid, 'sanpier_key'], pk[truth.at[q.mid, 'truth_pid']]}
            s[np.abs(lp - q.prec) > 300] = -1
            top = np.argpartition(-s, RT.PRE)[:RT.PRE]
            top = top[s[top] > 0]
            for j in top:
                if lkey[j] in tks:
                    continue
                sc, nm = RT.modcos(q.mz, q.w, q.prec, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], RT.TOL)
                res.append((q.mid, int(j), float(sc), int(nm), float(q.prec - lp[j])))
        if (c0 // 32) % 20 == 0:
            print(f'{sl.stop}/{len(Q)} {time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(res, columns=['mid', 'lrow', 'modcos', 'nmatch', 'delta'])
    R = R.sort_values('modcos', ascending=False).drop_duplicates(['mid', 'lrow'])
    R['psmiles'] = lsmi[R.lrow.values]; R['pskey'] = lkey[R.lrow.values]
    R = R.sort_values(['mid', 'modcos'], ascending=[True, False])
    R['prank'] = R.groupby('mid').cumcount() + 1
    R = R[R.prank <= a.k].copy()
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tfp = {m: gen.GetFingerprint(Chem.MolFromSmiles(psm[truth.at[m, 'truth_pid']])) for m in R.mid.unique()}
    R['tani_truth'] = [DataStructs.TanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), tfp[m])
                       for m, s in zip(R.mid, R.psmiles)]
    R.to_parquet(f'{OUT}/parents_sim.parquet')
    n = len(M)
    for kk in (1, 3, 6, 20):
        tm = R[R.prank <= kk].groupby('mid').tani_truth.max().reindex(M.mid).fillna(0)
        print(f'k{kk}: best parent Tanimoto median {tm.median():.2f} >=0.5 {(tm >= .5).mean():.2f} >=0.7 {(tm >= .7).mean():.2f}')
    print('mols with sim parents', R.mid.nunique(), 'of', n, 'modcos top-1 median', R[R.prank == 1].modcos.median().round(3),
          f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
