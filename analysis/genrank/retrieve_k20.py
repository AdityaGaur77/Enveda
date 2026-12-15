"""genrank copy of analysis/siteloc/retrieve.py: KEEP=20, np stratum only, output work/genrank/parents_k20.parquet.
Spectrum-only parent (analog) retrieval for hardbench molecules -> work/siteloc/parents.parquet.

Query spectra: up to 3 bench spectra of the molecule's main adduct ([M+H]+ first, then [M-H]-, then the most common).
Library: work/siteloc/lib.npz (train.parquet, same adduct only, |prec difference| <= 300 Da).
Excluded: every library spectrum whose inchikey14 equals the truth key; the retrieved parents are also re-keyed with a
stereo-stripped, tautomer-canonical InChIKey14 (same recipe as the sanpier kit) and dropped if that equals the truth's.
Prefilter: binned (0.1 Da) fragment cosine + neutral-loss cosine, top 300 spectra; then exact modified cosine
(own numba code, tol 0.02 Da, greedy one-to-one) ; best spectrum pair per library key; top 3 keys kept.

fiora_venv python -I -X utf8 analysis/siteloc/retrieve.py [--n 300]
"""
import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/siteloc'
HB = f'{ROOT}/work/hardbench'
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-', '[M-2H2O+H]+',
           '[M-H2O-H]-']
NB = 25000
NL_MAX = 400.0
TOL = 0.02
PRE = 300
KEEP = 20
TOPN = 30


def prep(mz, it, prec):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    ok = (mz < prec - 0.8) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) > TOPN:
        ix = np.argpartition(-it, TOPN)[:TOPN]; mz, it = mz[ix], it[ix]
    o = np.argsort(mz); mz, it = mz[o], np.sqrt(it[o])
    if len(mz):
        it = it / np.linalg.norm(it)
    return mz.astype(np.float32), it.astype(np.float32)


@njit(cache=True)
def modcos(ma, wa, pa, mb, wb, pb, tol):
    """Modified cosine: peaks pair if equal m/z or m/z shifted by the precursor difference; greedy by product."""
    d = pa - pb
    na, nb = len(ma), len(mb)
    cap = na * nb * 2
    sc = np.empty(cap, np.float64); ia = np.empty(cap, np.int64); ib = np.empty(cap, np.int64)
    c = 0
    for i in range(na):
        for j in range(nb):
            x = ma[i] - mb[j]
            if abs(x) <= tol or abs(x - d) <= tol:
                sc[c] = wa[i] * wb[j]; ia[c] = i; ib[c] = j; c += 1
    o = np.argsort(-sc[:c])
    ua = np.zeros(na, np.bool_); ub = np.zeros(nb, np.bool_)
    s = 0.0; n = 0
    for t in o:
        i, j = ia[t], ib[t]
        if not ua[i] and not ub[j]:
            ua[i] = True; ub[j] = True; s += sc[t]; n += 1
    return s, n


def vecs(mzl, wl, precl):
    rows, cols, vals, nrows, ncols, nvals = [], [], [], [], [], []
    for r, (mz, w, p) in enumerate(zip(mzl, wl, precl)):
        b = np.minimum((mz * 10).astype(np.int64), NB - 1)
        rows.append(np.full(len(b), r)); cols.append(b); vals.append(w)
        nl = p - mz
        k = nl < NL_MAX
        nrows.append(np.full(k.sum(), r)); ncols.append((nl[k] * 10).astype(np.int64)); nvals.append(w[k])
    n = len(mzl)
    F = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, NB), dtype=np.float32)
    N = sp.csr_matrix((np.concatenate(nvals), (np.concatenate(nrows), np.concatenate(ncols))), shape=(n, int(NL_MAX * 10) + 1),
                      dtype=np.float32)
    nn = np.sqrt(np.asarray(N.multiply(N).sum(1)).ravel()); nn[nn == 0] = 1
    N = sp.diags(1 / nn).dot(N).tocsr()
    return F, N


def skey(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(str(smi))
        Chem.RemoveStereochemistry(m)
        m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=0); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    t0 = time.time()
    L = np.load(f'{OUT}/lib.npz')
    lk, la, lp, off, lmz, lw = L['key'], L['adduct'], L['prec'], L['off'], L['mz'], L['w']
    K = pd.read_parquet(f'{OUT}/keys.parquet'); kstr = K.key.values; ksmi = K.smiles.values
    kidx = {k: i for i, k in enumerate(kstr)}
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np']
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet', columns=['mid', 'spec', 'adduct', 'prec', 'mz', 'it'])
    if a.n:
        M = M.sample(n=a.n, random_state=1) if a.n < len(M) else M
    S = S[S.mid.isin(set(M.mid))]
    # query spectra
    Q = []
    for mid, g in S.groupby('mid', sort=False):
        vc = g.adduct.value_counts()
        ad = '[M+H]+' if '[M+H]+' in vc.index else ('[M-H]-' if '[M-H]-' in vc.index else vc.index[0])
        for r in g[g.adduct == ad].sort_values('spec').head(3).itertuples():
            mz, w = prep(r.mz, r.it, r.prec)
            if len(mz) >= 3:
                Q.append(dict(mid=mid, spec=r.spec, adduct=ad, prec=r.prec, mz=mz, w=w))
    Q = pd.DataFrame(Q)
    truth = M.set_index('mid')
    print('query spectra', len(Q), 'mols', Q.mid.nunique(), flush=True)
    res = []
    for ad, qg in Q.groupby('adduct'):
        code = ADDUCTS.index(ad)
        rows = np.where(la == code)[0]
        mzl = [lmz[off[i]:off[i + 1]] for i in rows]; wl = [lw[off[i]:off[i + 1]] for i in rows]
        LF, LN = vecs(mzl, wl, lp[rows])
        LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
        QF, QN = vecs(list(qg.mz), list(qg.w), qg.prec.values)
        print(ad, 'lib spectra', len(rows), 'queries', len(qg), round(time.time() - t0), 's', flush=True)
        qg = qg.reset_index(drop=True)
        prow = lp[rows]; krow = lk[rows]
        for c0 in range(0, len(qg), 32):
            sl = slice(c0, min(c0 + 32, len(qg)))
            Sc = (QF[sl] @ LFt).toarray() + (QN[sl] @ LNt).toarray()
            for qi in range(sl.start, sl.stop):
                q = qg.iloc[qi]
                s = Sc[qi - sl.start]
                tk = kidx.get(truth.at[q.mid, 'key'], -1)
                bad = (np.abs(prow - q.prec) > PRE) | (krow == tk)
                s[bad] = -1
                top = np.argpartition(-s, PRE)[:PRE]
                top = top[s[top] > 0]
                for j in top:
                    li = rows[j]
                    sc, nm = modcos(q.mz, q.w, q.prec, lmz[off[li]:off[li + 1]], lw[off[li]:off[li + 1]], lp[li], TOL)
                    res.append((q.mid, int(q.spec), int(li), int(lk[li]), float(sc), int(nm), float(q.prec - lp[li])))
    R = pd.DataFrame(res, columns=['mid', 'qspec', 'lrow', 'kid', 'modcos', 'nmatch', 'delta'])
    R = R.sort_values('modcos', ascending=False).drop_duplicates(['mid', 'kid'])
    R = R.groupby('mid').head(KEEP * 3).copy()
    R['pkey'] = kstr[R.kid.values]; R['psmiles'] = ksmi[R.kid.values]
    R['pskey'] = [skey(s) for s in R.psmiles]
    R = R.merge(M[['mid', 'key', 'sanpier_key', 'stratum']], on='mid')
    leak = (R.pkey == R.key) | (R.pskey == R.sanpier_key)
    print('dropped by stereo/tautomer key check', int(leak.sum()), flush=True)
    R = R[~leak].sort_values(['mid', 'modcos'], ascending=[True, False])
    R['prank'] = R.groupby('mid').cumcount() + 1
    R = R[R.prank <= KEEP]
    R.to_parquet(f'{ROOT}/work/genrank/parents_k20.parquet')
    print('mols with a parent', R.mid.nunique(), 'of', M.shape[0], 'time', round(time.time() - t0), 's')
    print(R.groupby('prank').modcos.describe())


if __name__ == '__main__':
    main()
