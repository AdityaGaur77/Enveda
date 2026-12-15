"""ISDB-LOTUS core (r1213): pack loading, query consensus, in-silico cosine, mass window. Pure numpy; shared by the Kaggle cell
(isdb_cell.py embeds this file verbatim) and the offline bench (isdb_bench.py), so bench and cell run the same code."""
import numpy as np

PROTON = 1.007276
TOL = 0.01          # Da; CFM-ID peaks are exact, timsTOF ~5 ppm
TOPQ = 60           # query peaks kept (= vt_core.ps_consensus PS_TOPK)
NEUTRAL = {'[M+H]+': (-PROTON, 'pos'), '[M-H]-': (PROTON, 'neg')}   # ISDB has only these two ion types


class Pack:
    def __init__(self, d):
        import pandas as pd
        m = pd.read_parquet(f'{d}/isdb_meta.parquet')
        o = np.argsort(m['mass'].values)
        self.mass = m['mass'].values[o].astype(np.float64); self.ik = m['ik14'].values[o]; self.smi = m['smiles'].values[o]
        self.spec = {}
        for pol in ('pos', 'neg'):
            z = np.load(f'{d}/isdb_spec_{pol}.npz')
            self.spec[pol] = (dict(zip(z['ik14'].tolist(), range(len(z['ik14'])))), z['off'], z['mz'], z['it'])

    def window(self, M, ppm=10.0):
        """ISDB rows whose neutral mass is within ppm of M -> index array into ik/smi"""
        d = M * ppm * 1e-6
        return np.arange(np.searchsorted(self.mass, M - d), np.searchsorted(self.mass, M + d, 'right'))

    def ref(self, pol, ik):
        idx, off, mz, it = self.spec[pol]; j = idx.get(ik)
        if j is None:
            return None
        a, b = off[j], off[j + 1]; w = np.sqrt(it[a:b].astype(np.float64))
        return mz[a:b].astype(np.float64), w / np.linalg.norm(w)


def consensus(rows):
    """rows: [(precursor_mz, mzs, intensities)] of one molecule and one adduct -> (mz[], unit-norm sqrt weights[]) or None"""
    prec = float(np.median([r[0] for r in rows])); acc = {}
    for _, mz, it in rows:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64); ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any():
            continue
        for b, v in zip(np.round(mz[ok] / 0.01).astype(np.int64), np.sqrt(it[ok] / it[ok].max())):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc)); v = np.array([acc[x] for x in b]); keep = np.sort(np.argsort(-v)[:TOPQ])
    v = v[keep]; return b[keep] * 0.01, v / np.linalg.norm(v)


def cosine(q, r):
    """greedy one-to-one matched cosine of two (mz, unit weights) spectra at TOL"""
    if q is None or r is None:
        return np.nan
    (qm, qw), (rm, rw) = q, r
    lo = np.searchsorted(rm, qm - TOL); hi = np.searchsorted(rm, qm + TOL, 'right'); cand = []
    for i in np.flatnonzero(hi > lo):
        for j in range(lo[i], hi[i]):
            cand.append((qw[i] * rw[j], i, j))
    cand.sort(reverse=True); uq, ur = set(), set(); s = 0.0
    for p, i, j in cand:
        if i in uq or j in ur:
            continue
        uq.add(i); ur.add(j); s += p
    return s


def mol_queries(rows):
    """rows: [(adduct, precursor_mz, mzs, intensities)] of one molecule -> {pol: (neutral mass, consensus)} for [M+H]+ / [M-H]-"""
    out = {}
    for ad, (shift, pol) in NEUTRAL.items():
        g = [(p, m, i) for a, p, m, i in rows if a == ad]
        if g:
            cs = consensus(g)
            if cs is not None:
                out[pol] = (float(np.median([x[0] for x in g])) + shift, cs)
    return out


def isdb_cos(pack, q, ik):
    """best cosine of a molecule's queries against the ISDB spectra of structure ik (nan = not covered)"""
    best = np.nan
    for pol, (_, cs) in q.items():
        v = cosine(cs, pack.ref(pol, ik))
        if np.isfinite(v) and not (best >= v):
            best = v
    return best
