"""graft idea: 'in-silico modified cosine' = analog (parent) retrieval over the WHOLE pool with no parent spectrum
and no neural model. The pool ships the in-silico fragment masses of every structure (pool_frag_mass.npy, MetFrag-lite,
<= 2 bond cuts). A query peak supports a pool structure P if
    its neutral mass f (mz - proton, H shift -2..+2) is a fragment mass of P            (fragment without the edit)
 or its neutral LOSS  M - f is a fragment mass of P                                    (fragment holding the edit:
                                                   the complementary piece of P is unchanged, whatever the mass gap)
Score = sum over peaks of sqrt-intensity weight x IDF (rare masses count more); variants divide by sqrt / log of P's
fragment count (big molecules match by chance). Parents = top K within +-WIN Da; the truth row is excluded.

fiora_venv python -I -X utf8 analysis/graft/frag_parents.py [--n 600] [--k 20]
Output work/graft/parents_frag_<variant>.parquet + printed best-parent Tanimoto table.
"""
import argparse
import time

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
HB = f'{ROOT}/work/hardbench'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
PROTON = 1.00727646688
H = 1.00782503
SHIFTS = (-2, -1, 0, 1, 2)
NBLOCK = 5
MINF = 40.0
VARIANTS = ('raw', 'sqrt', 'log', 'frac')


def query_peaks(g, topn=30):
    """Merged [M+H]+ query: neutral fragment masses + weights (sqrt intensity, L2)."""
    mz = np.concatenate([np.asarray(r.mz, float) for r in g.itertuples()])
    it = np.concatenate([np.asarray(r.it, float) / max(np.asarray(r.it, float).max(), 1e-9) for r in g.itertuples()])
    prec = float(g.prec.iloc[0])
    ok = (mz < prec - 0.8) & (it > 0) & (mz > MINF + 2)
    mz, it = np.round(mz[ok], 2), it[ok]
    if not len(mz):
        return None
    u, inv = np.unique(mz, return_inverse=True)
    s = np.zeros(len(u)); np.add.at(s, inv, it)
    if len(u) > topn:
        ix = np.argpartition(-s, topn)[:topn]; u, s = u[ix], s[ix]
    w = np.sqrt(s); w = w / np.linalg.norm(w)
    return u - PROTON, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=600); ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--win', type=float, default=300.0)
    a = ap.parse_args()
    t0 = time.time()
    P = pd.read_parquet(f'{POOL}/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    pmass = P.mass.values; pkey = P.key.values; psm = P.smiles.values; N = len(P)
    fm = np.load(f'{POOL}/pool_frag_mass.npy', mmap_mode='r'); off = np.load(f'{POOL}/pool_frag_off.npy')
    nfr = np.diff(off).astype(np.float32)
    FP = np.load(f'{OUT}/pool_morgan2048.npy', mmap_mode='r')
    M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet'); M = M[M.stratum == 'np']
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet', columns=['mid', 'spec', 'adduct', 'prec', 'mz', 'it'])
    S = S[S.mid.isin(set(M.mid)) & (S.adduct == '[M+H]+')]
    M = M[M.mid.isin(set(S.mid))]
    if a.n and a.n < len(M):
        M = M.sample(n=a.n, random_state=0)
    Q = []
    for mid, g in S[S.mid.isin(set(M.mid))].groupby('mid', sort=False):
        q = query_peaks(g.sort_values('spec').head(3))
        if q is not None:
            Q.append((mid,) + q)
    M = M.set_index('mid').loc[[q[0] for q in Q]]
    nq = len(Q); k = a.k
    target = M.target_mass.values; tpid = M.truth_pid.values; skey = M.sanpier_key.values
    print('queries', nq, f'{time.time() - t0:.0f}s', flush=True)
    bs = {v: np.full((nq, k), -np.inf, np.float32) for v in VARIANTS}
    bi = {v: np.zeros((nq, k), np.int64) for v in VARIANTS}
    edges = np.linspace(0, N, NBLOCK + 1).astype(int)
    for b in range(NBLOCK):
        m0, m1 = edges[b], edges[b + 1]
        f = np.asarray(fm[off[m0]:off[m1]])
        ids = np.repeat(np.arange(m1 - m0, dtype=np.int32), np.diff(off[m0:m1 + 1]))
        keep = f >= MINF
        bins = np.rint(f[keep] * 100).astype(np.int32); ids = ids[keep]
        o = np.argsort(bins, kind='stable'); bins = bins[o]; ids = ids[o]; del o, f, keep
        nb = int(bins[-1]) + 3
        start = np.searchsorted(bins, np.arange(nb + 1))
        bm = pmass[m0:m1]; bn = nfr[m0:m1]; nmol = m1 - m0
        for qi, (mid, fq, w) in enumerate(Q):
            Mq = target[qi]
            sc = np.zeros(nmol, np.float32)
            for f_i, w_i in zip(fq, w):
                hit = []
                for base in (f_i, Mq - f_i):
                    for h in SHIFTS:
                        x = base - h * H
                        if x < MINF or x > Mq + 300:
                            continue
                        c = int(round(x * 100))
                        if 1 <= c < nb - 1:
                            hit.append(ids[start[c - 1]:start[c + 2]])
                if not hit:
                    continue
                u = np.unique(np.concatenate(hit))
                if len(u):
                    sc[u] += w_i * np.log(nmol / len(u))
            bad = np.abs(bm - Mq) > a.win
            if m0 <= tpid[qi] < m1:
                bad[tpid[qi] - m0] = True
            sc[bad] = -np.inf
            for v, s in (('raw', sc), ('sqrt', sc / np.sqrt(bn + 1)), ('log', sc / np.log(bn + 3)),
                         ('frac', sc / (bn + 20) ** 0.25)):
                kk = min(k, nmol)
                top = np.argpartition(-s, kk - 1)[:kk]
                cs = np.concatenate([bs[v][qi], s[top]]); ci = np.concatenate([bi[v][qi], top + m0])
                oo = np.argsort(-cs)[:k]; bs[v][qi] = cs[oo]; bi[v][qi] = ci[oo]
        print(f'block {b + 1}/{NBLOCK} {time.time() - t0:.0f}s', flush=True)
        del bins, ids, start
    TF = np.unpackbits(np.asarray(FP[tpid]), axis=1).astype(np.float32); tcnt = TF.sum(1)
    for v in VARIANTS:
        rows = []
        for qi in range(nq):
            for r in range(k):
                j = int(bi[v][qi, r])
                if not np.isfinite(bs[v][qi, r]) or pkey[j] == skey[qi]:
                    continue
                pf = np.unpackbits(np.asarray(FP[j])).astype(np.float32); it = float((pf * TF[qi]).sum())
                rows.append((Q[qi][0], r + 1, psm[j], pkey[j], float(bs[v][qi, r]), it / (pf.sum() + tcnt[qi] - it + 1e-9),
                             float(pmass[j] - target[qi])))
        R = pd.DataFrame(rows, columns=['mid', 'prank', 'psmiles', 'pskey', 'modcos', 'tani_truth', 'dmass'])
        R.to_parquet(f'{OUT}/parents_frag_{v}.parquet')
        out = []
        for kk in (1, 3, 6, 20):
            tm = R[R.prank <= kk].groupby('mid').tani_truth.max().reindex(M.index).fillna(0)
            out.append(f'k{kk}: median {tm.median():.2f} >=0.5 {(tm >= .5).mean():.2f} >=0.7 {(tm >= .7).mean():.2f}')
        print(f'{v:5s} | best parent Tanimoto |', ' | '.join(out), '| same-mass share', round((R.dmass.abs() < 0.01).mean(), 3),
              flush=True)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
