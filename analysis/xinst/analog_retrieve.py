"""Cross-instrument study, step 4a: analog-parent retrieval for the study units (truth excluded).

Same recipe as analysis/siteloc/retrieve.py: library work/siteloc/lib.npz (train.parquet, <= 3 spectra per key/adduct,
top 30 peaks, sqrt), same adduct, |delta prec| <= 300 Da; prefilter binned fragment + neutral-loss cosine top 300;
rescore with modified cosine (tol 0.02).  Excluded: every library spectrum whose METRIC key (train_structs.key)
equals the truth's.  Query = up to 3 timsTOF spectra of the unit's main adduct.
Rescoring variants (learned in evaluate.py on TRAIN units): base modcos, power/m-z transform (learned.json pow_best),
reliability weights (rel_mult.npy).  Per (unit, library key): best pair per variant.  Keeps the union of the top 25
keys per variant.  Out: work/xinst/analog_cands.parquet

py -3.11 -I -X utf8 analysis/xinst/analog_retrieve.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit, prange

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib as S  # noqa: E402

R = 'C:/Users/adity/Downloads/Enveda'
W = f'{R}/work/xinst'
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-', '[M-2H2O+H]+',
           '[M-H2O-H]-']
NB = 25000
NL_MAX = 400.0
TOL = 0.02
PRE = 300
TOPN = 30
KEEP = 25


@njit(cache=True, parallel=True)
def rel_it(off, w):
    it = np.empty(len(w), np.float32)
    for i in prange(len(off) - 1):
        mx = 0.0
        for k in range(off[i], off[i + 1]):
            mx = max(mx, w[k] * w[k])
        for k in range(off[i], off[i + 1]):
            it[k] = w[k] * w[k] / mx if mx > 0 else 0.0
    return it


@njit(cache=True, parallel=True)
def rescore(qi, li, qoff, qmz, qw, qp, loff, lmz, lw, lp, tol):
    n = len(qi)
    mc = np.zeros(n, np.float32); nm = np.zeros(n, np.int16)
    for t in prange(n):
        a, b = qoff[qi[t]], qoff[qi[t] + 1]; u, v = loff[li[t]], loff[li[t] + 1]
        sh = qp[qi[t]] - lp[li[t]]
        if abs(sh) < 2 * tol:
            sh = 0.0
        c, _, k = S.one_pair(qmz[a:b], qw[a:b], qw[a:b], lmz[u:v], lw[u:v], lw[u:v], tol, sh)
        mc[t] = c; nm[t] = k
    return mc, nm


def vecs(off, mz, w, prec, rows):
    r_, c_, v_, nr, nc, nv = [], [], [], [], [], []
    for r, i in enumerate(rows):
        m = mz[off[i]:off[i + 1]]; x = w[off[i]:off[i + 1]]
        b = np.minimum((m * 10).astype(np.int64), NB - 1)
        r_.append(np.full(len(b), r)); c_.append(b); v_.append(x)
        nl = prec[i] - m; k = (nl < NL_MAX) & (nl > 0)
        nr.append(np.full(k.sum(), r)); nc.append((nl[k] * 10).astype(np.int64)); nv.append(x[k])
    n = len(rows)
    F = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(n, NB), dtype=np.float32)
    N = sp.csr_matrix((np.concatenate(nv), (np.concatenate(nr), np.concatenate(nc))), shape=(n, int(NL_MAX * 10) + 1),
                      dtype=np.float32)
    nn = np.sqrt(np.asarray(N.multiply(N).sum(1)).ravel()); nn[nn == 0] = 1
    return F, sp.diags(1 / nn).dot(N).tocsr()


def main():
    t0 = time.time()
    L = np.load(f'{R}/work/siteloc/lib.npz')
    lk, la, lp, loff, lmz, lw, linst = L['key'], L['adduct'], L['prec'], L['off'], L['mz'], L['w'], L['inst']
    K = pd.read_parquet(f'{R}/work/siteloc/keys.parquet')
    st = pd.read_parquet(f'{R}/work/cache/train_structs.parquet', columns=['inchikey14', 'key'])
    mk = st.set_index('inchikey14').key.reindex(K.key.values).fillna('').values  # metric key per lib key id
    lmk = mk[lk]
    lit = rel_it(loff, lw)
    lside = (linst != 1).astype(np.int64)  # inst code 1 = timsTOF
    learned = json.load(open(f'{W}/learned.json'))
    b, a, npre = learned['pow_best']
    mult = np.load(f'{W}/rel_mult.npy')
    dummy = np.ones((2, S.NBIN))
    lw_pow = S.make_weights(loff, lmz, lit, lp, lside, float(b), float(a), bool(npre), dummy, False)
    lw_rel = S.make_weights(loff, lmz, lit, lp, lside, 0.5, 0.0, False, mult, True)
    print('lib weights', round(time.time() - t0), flush=True)
    # queries
    U = pd.read_parquet(f'{W}/units.parquet'); Q = pd.read_parquet(f'{W}/qspec.parquet')
    Z = np.load(f'{W}/sub.npz')
    so, smz, sit, sprec = Z['off'], Z['mz'], Z['it'], Z['prec']
    Q = Q.sort_values(['uid', 'qs']).groupby('uid').head(3)
    qo = [0]; QM = []; QI = []; qp = []; quid = []
    for r in Q.itertuples():
        m = smz[so[r.qs]:so[r.qs + 1]].astype(np.float64); v = sit[so[r.qs]:so[r.qs + 1]].astype(np.float64)
        ok = (m < r.precursor_mz - 0.8) & (v > 0); m, v = m[ok], v[ok]
        if len(m) < 3:
            continue
        if len(m) > TOPN:
            ix = np.argpartition(-v, TOPN)[:TOPN]; m, v = m[ix], v[ix]
        o = np.argsort(m); m, v = m[o], v[o] / v.max()
        QM.append(m.astype(np.float32)); QI.append(v.astype(np.float32)); qo.append(qo[-1] + len(m))
        qp.append(r.precursor_mz); quid.append(r.uid)
    qoff = np.array(qo, np.int64); qmz = np.concatenate(QM); qit = np.concatenate(QI); qp = np.array(qp); quid = np.array(quid)
    qside = np.zeros(len(qp), np.int64)
    qw = S.make_weights(qoff, qmz, qit, qp, qside, 0.5, 0.0, False, dummy, False)
    qw_pow = S.make_weights(qoff, qmz, qit, qp, qside, float(b), float(a), bool(npre), dummy, False)
    qw_rel = S.make_weights(qoff, qmz, qit, qp, qside, 0.5, 0.0, False, mult, True)
    uad = U.set_index('uid').adduct; utk = U.set_index('uid').key
    print('queries', len(qp), round(time.time() - t0), flush=True)
    QI_, LI_ = [], []
    qad = uad.reindex(quid).values
    for ad in pd.unique(qad):
        code = ADDUCTS.index(ad)
        rows = np.where(la == code)[0]
        LF, LN = vecs(loff, lmz, lw, lp, rows)
        LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
        qq = np.where(qad == ad)[0]
        QF, QN = vecs(qoff, qmz, qw, qp, qq)
        for c0 in range(0, len(qq), 64):
            s = (QF[c0:c0 + 64] @ LFt).toarray() + (QN[c0:c0 + 64] @ LNt).toarray()
            for j in range(s.shape[0]):
                qi = qq[c0 + j]
                x = s[j]
                bad = (np.abs(lp[rows] - qp[qi]) > 300) | (lmk[rows] == utk[quid[qi]])
                x[bad] = -1
                top = np.argpartition(-x, PRE)[:PRE]; top = top[x[top] > 0]
                QI_.append(np.full(len(top), qi)); LI_.append(rows[top])
        print(ad, len(rows), len(qq), round(time.time() - t0), flush=True)
    qi = np.concatenate(QI_); li = np.concatenate(LI_)
    mc0, nm0 = rescore(qi, li, qoff, qmz, qw, qp, loff, lmz, lw, lp, TOL)
    mcp, nmp = rescore(qi, li, qoff, qmz, qw_pow, qp, loff, lmz, lw_pow, lp, TOL)
    mcr, nmr = rescore(qi, li, qoff, qmz, qw_rel, qp, loff, lmz, lw_rel, lp, TOL)
    D = pd.DataFrame({'uid': quid[qi], 'lkey': lk[li], 'mkey': lmk[li], 'linst_tims': (linst[li] == 1).astype(np.int8),
                      'delta': (qp[qi] - lp[li]).astype(np.float32), 'mc': mc0, 'nm': nm0, 'mcp': mcp, 'nmp': nmp,
                      'mcr': mcr, 'nmr': nmr})
    agg = D.groupby(['uid', 'mkey']).agg(mc=('mc', 'max'), nm=('nm', 'max'), mcp=('mcp', 'max'), mcr=('mcr', 'max'),
                                         nhit=('mc', 'size'), delta=('delta', lambda x: float(x.iloc[np.argmin(np.abs(x.values))])),
                                         tims=('linst_tims', 'max'), lkey=('lkey', 'first')).reset_index()
    keep = np.zeros(len(agg), bool)
    for col in ['mc', 'mcp', 'mcr']:
        r = agg.groupby('uid')[col].rank(ascending=False, method='first')
        keep |= (r <= KEEP).values
    agg = agg[keep].copy()
    agg['psmiles'] = K.smiles.values[agg.lkey.values]
    agg = agg.merge(U[['uid', 'key', 'smiles', 'split', 'np']].rename(columns={'key': 'tkey', 'smiles': 'tsmiles'}), on='uid')
    agg.to_parquet(f'{W}/analog_cands.parquet', index=False)
    print('cands', len(agg), 'units', agg.uid.nunique(), 'leak rows', int((agg.mkey == agg.tkey).sum()), round(time.time() - t0))


if __name__ == '__main__':
    main()
