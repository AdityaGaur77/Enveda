"""Library-hidden precision test for "promote a library match to rank 1 when score >= t and matched peaks >= n".

Index = train.parquet cleaned cache (work/cache) + stardjyeah/casmi26-extlib spectra (parquet only).
Search: precursor m/z within 10 ppm, same polarity. Scores: greedy cosine (sqrt intensity, 0.01 Da) and
entropy similarity (Li 2021 weighted, same pairs). For each matched-peak floor n in 3..8 we keep the best
candidate with >= n matched peaks.

Query sets (all molecule-level = max over up to 6 spectra of the structure, plus spectrum-level):
  Q1 false: timsTOF train structures (enveda-180 sample + all enveda-np-examples); ALL spectra of the
     structure (train + extlib, metric key) are hidden.  Any gate pass = false promotion.
  Q3 cross-instrument true proxy: same queries, only timsTOF spectra of the structure hidden; structures that keep a
     non-timsTOF reference of the same polarity in the window.  Pass with same key = true promotion.
  Q2 extlib true: stardj spectra; hide the query spectrum and its exact duplicates; structures with another
     extlib spectrum in the window.
  Q4 visible test (400 enveda molecules): best train hit vs best extlib hit, no hiding.
Out: work/extlib/search_*.parquet
"""
import time, sys
import numpy as np, pandas as pd
from numba import njit, prange

R = 'C:/Users/adity/Downloads/Enveda'
W = f'{R}/work/extlib'
NS = np.arange(3, 9)
MAXP = 150
TOL = 0.01
PPM = 10.0


def clean(mz, it, prec):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    if prec is not None and np.isfinite(prec):
        ok &= mz <= prec + 2.0
    mz, it = mz[ok], it[ok]
    if len(it) == 0:
        return mz, it
    it = it / it.max()
    k = it >= 0.001
    mz, it = mz[k], it[k]
    o = np.argsort(mz)
    return mz[o], it[o]


@njit(cache=True)
def topcap(mz, it, cap):
    if len(mz) <= cap:
        return mz, it
    o = np.argsort(-it)[:cap]
    o = np.sort(o)
    return mz[o], it[o]


@njit(cache=True)
def weights(it):
    # cosine weights (sqrt, L2) and entropy weights (Li 2021)
    s = np.sqrt(it)
    c = s / np.sqrt(np.sum(s * s))
    p = it / np.sum(it)
    S = 0.0
    for x in p:
        if x > 0:
            S -= x * np.log(x)
    if S < 3.0:
        w = 0.25 + S * 0.25
        q = p ** w
        p = q / np.sum(q)
    return c, p


@njit(cache=True)
def pair_scores(qmz, qc, qe, cmz, cc, ce, tol):
    # collect candidate pairs within tol
    n1 = len(qmz); n2 = len(cmz)
    cap = n1 * 8
    ia = np.empty(cap, np.int64); ja = np.empty(cap, np.int64); sa = np.empty(cap, np.float64)
    m = 0
    j0 = 0
    for i in range(n1):
        while j0 < n2 and cmz[j0] < qmz[i] - tol:
            j0 += 1
        j = j0
        while j < n2 and cmz[j] <= qmz[i] + tol and m < cap:
            ia[m] = i; ja[m] = j; sa[m] = qc[i] * cc[j]
            m += 1
            j += 1
    if m == 0:
        return 0.0, 0.0, 0
    ia = ia[:m]; ja = ja[:m]; sa = sa[:m]
    o = np.argsort(-sa)
    ui = np.zeros(n1, np.bool_); uj = np.zeros(n2, np.bool_)
    cos = 0.0; nm = 0
    D = np.log(2.0) * 2.0  # all unmatched
    for t in o:
        i = ia[t]; j = ja[t]
        if ui[i] or uj[j]:
            continue
        ui[i] = True; uj[j] = True
        cos += sa[t]; nm += 1
        a = np.float64(qe[i]); b = np.float64(ce[j])
        # replace unmatched contribution (a+b) ln2 with matched one
        D -= (a + b) * np.log(2.0)
        D += a * np.log(a) + b * np.log(b) - (a + b) * np.log((a + b) / 2.0)
    ent = 1.0 - D / np.log(4.0)
    return cos, ent, nm


@njit(cache=True, parallel=True)
def run_queries(q_off, q_mz, q_c, q_e, q_prec, q_mode, q_key, q_dup, q_excl,
                off, mz, cw, ew, prec_sorted, order, mode, key, dup, istims, src, ns, tol, ppm):
    """q_excl: 0 hide same key; 1 hide same key only if timsTOF; 2 hide same dup group.
    returns best cos / ent / idx per (query, n, kind) ; kind 0 = any source, 1 = train only, 2 = extlib only."""
    nq = len(q_prec); K = len(ns)
    bc = np.full((nq, K, 3), -1.0); bci = np.full((nq, K, 3), -1, np.int64)
    be = np.full((nq, K, 3), -1.0); bei = np.full((nq, K, 3), -1, np.int64)
    bcn = np.zeros((nq, K, 3), np.int64); ben = np.zeros((nq, K, 3), np.int64)
    nwin = np.zeros(nq, np.int64); nsame = np.zeros(nq, np.int64)
    for q in prange(nq):
        p = q_prec[q]
        d = p * ppm * 1e-6
        lo = np.searchsorted(prec_sorted, p - d)
        hi = np.searchsorted(prec_sorted, p + d, side='right')
        a = q_off[q]; b = q_off[q + 1]
        qmz = q_mz[a:b]; qc = q_c[a:b]; qe = q_e[a:b]
        if b - a == 0:
            continue
        for t in range(lo, hi):
            x = order[t]
            if mode[x] != q_mode[q]:
                continue
            if q_excl[q] == 0 and key[x] == q_key[q]:
                continue
            if q_excl[q] == 1 and key[x] == q_key[q] and istims[x]:
                continue
            if q_excl[q] == 2 and dup[x] == q_dup[q]:
                continue
            u = off[x]; v = off[x + 1]
            if v - u == 0:
                continue
            nwin[q] += 1
            if key[x] == q_key[q]:
                nsame[q] += 1
            cos, ent, nm = pair_scores(qmz, qc, qe, mz[u:v], cw[u:v], ew[u:v], tol)
            kk = 1 + src[x]
            for k in range(K):
                if nm < ns[k]:
                    break
                for kind in (0, kk):
                    if cos > bc[q, k, kind]:
                        bc[q, k, kind] = cos; bci[q, k, kind] = x; bcn[q, k, kind] = nm
                    if ent > be[q, k, kind]:
                        be[q, k, kind] = ent; bei[q, k, kind] = x; ben[q, k, kind] = nm
    return bc, bci, bcn, be, bei, ben, nwin, nsame


def csr_weights(off, mz, it):
    n = len(off) - 1
    no = np.zeros(n + 1, np.int64); M = []; C = []; E = []
    for i in range(n):
        m, v = topcap(mz[off[i]:off[i + 1]].astype(np.float64), it[off[i]:off[i + 1]].astype(np.float64), MAXP)
        if len(m):
            c, e = weights(v)
        else:
            c = e = v
        M.append(m); C.append(c); E.append(e); no[i + 1] = no[i] + len(m)
    return no, np.concatenate(M), np.concatenate(C), np.concatenate(E)


@njit(cache=True)
def csr_weights_nb(off, mz, it, cap):
    n = len(off) - 1
    cnt = np.zeros(n, np.int64)
    for i in range(n):
        cnt[i] = min(off[i + 1] - off[i], cap)
    no = np.zeros(n + 1, np.int64)
    for i in range(n):
        no[i + 1] = no[i] + cnt[i]
    M = np.empty(no[-1], np.float32); C = np.empty(no[-1], np.float32); E = np.empty(no[-1], np.float32)
    for i in range(n):
        if cnt[i] == 0:
            continue
        m, v = topcap(mz[off[i]:off[i + 1]].astype(np.float64), it[off[i]:off[i + 1]].astype(np.float64), cap)
        c, e = weights(v)
        M[no[i]:no[i + 1]] = m.astype(np.float32); C[no[i]:no[i + 1]] = c; E[no[i]:no[i + 1]] = e
    return no, M, C, E


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261108)
    # ---------------- train index
    off = np.load(f'{R}/work/cache/spec_off.npy'); mz = np.load(f'{R}/work/cache/spec_mz.npy'); it = np.load(f'{R}/work/cache/spec_it.npy')
    meta = pd.read_parquet(f'{R}/work/cache/spec_meta.parquet', columns=['precursor_mz', 'mode', 'sid', 'lib', 'instr', 'adduct'])
    st = pd.read_parquet(f'{R}/work/cache/train_structs.parquet', columns=['sid', 'key'])
    tkey = st.set_index('sid').key.reindex(np.arange(st.sid.max() + 1)).values
    meta['key'] = tkey[meta.sid.values]
    print('train loaded', time.time() - t0, flush=True)
    toff, tmz, tcw, tew = csr_weights_nb(off, mz, it, MAXP)
    del mz, it
    print('train weights', time.time() - t0, flush=True)
    # ---------------- extlib
    ex = pd.read_parquet(f'{W}/dl/stardj/extlib.parquet')
    kk = pd.read_parquet(f'{W}/stardj_keys.parquet', columns=['mkey'])
    ex['key'] = kk.mkey.values
    ex = ex[ex.precursor_mz.notna() & ex.key.notna()].reset_index(drop=True)
    ex['mode'] = np.where(ex.ion_mode.str.lower().str.startswith('pos'), 1, -1)
    em, ei, eo = [], [], [0]
    for r in ex.itertuples():
        m, v = clean(r.mz, r.intensity, r.precursor_mz)
        em.append(m); ei.append(v); eo.append(eo[-1] + len(m))
    eoff = np.array(eo, np.int64); emz = np.concatenate(em); eit = np.concatenate(ei)
    eoff2, emz2, ecw, eew = csr_weights_nb(eoff, emz, eit, MAXP)
    sig = [ex.key[i] + '|' + ','.join(f'{x:.2f}' for x in emz2[eoff2[i]:eoff2[i + 1]]) for i in range(len(ex))]
    ex['dupg'] = pd.factorize(pd.Series(sig))[0]
    # ---------------- combined
    nT = len(meta); nE = len(ex)
    allkeys = pd.Index(pd.unique(np.concatenate([meta.key.values.astype(str), ex.key.values.astype(str)])))
    key = np.concatenate([allkeys.get_indexer(meta.key.values.astype(str)), allkeys.get_indexer(ex.key.values.astype(str))]).astype(np.int64)
    prec = np.concatenate([meta.precursor_mz.values, ex.precursor_mz.values]).astype(np.float64)
    mode = np.concatenate([meta['mode'].values, ex['mode'].values]).astype(np.int8)
    istims = np.concatenate([meta.instr.values == 0, np.zeros(nE, bool)])
    src = np.concatenate([np.zeros(nT, np.int64), np.ones(nE, np.int64)])
    dup = np.concatenate([-np.arange(1, nT + 1), ex.dupg.values]).astype(np.int64)
    off_all = np.concatenate([toff, toff[-1] + eoff2[1:]])
    mz_all = np.concatenate([tmz, emz2]); cw_all = np.concatenate([tcw, ecw]); ew_all = np.concatenate([tew, eew])
    good = np.isfinite(prec)
    order = np.argsort(np.where(good, prec, 1e9), kind='mergesort'); order = order[good[order]]
    prec_sorted = prec[order]
    print('index', nT, nE, time.time() - t0, flush=True)

    # ---------------- NP keys
    np_keys = set(pd.read_parquet(f'{R}/ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet', columns=['official_key14']).official_key14)
    np_keys |= set(pd.read_parquet(f'{R}/ext/lotus/lotus_ik14_counts.parquet').index)

    def run(qidx, excl, tag, extra):
        """qidx: index ids (into combined arrays) used as queries."""
        qidx = np.asarray(qidx, np.int64)
        qo = np.zeros(len(qidx) + 1, np.int64)
        qo[1:] = np.cumsum(off_all[qidx + 1] - off_all[qidx])
        sl = np.concatenate([np.arange(off_all[i], off_all[i + 1]) for i in qidx])
        res = run_queries(qo, mz_all[sl], cw_all[sl], ew_all[sl], prec[qidx], mode[qidx], key[qidx], dup[qidx],
                          np.full(len(qidx), excl, np.int64), off_all, mz_all, cw_all, ew_all, prec_sorted, order,
                          mode, key, dup, istims, src, NS, TOL, PPM)
        bc, bci, bcn, be, bei, ben, nwin, nsame = res
        rows = {'q': qidx, 'qkey': key[qidx], 'nwin': nwin, 'nsame': nsame}
        for k, n in enumerate(NS):
            for kind, nm in enumerate(['any', 'tr', 'ex']):
                rows[f'cos_{nm}_{n}'] = bc[:, k, kind]
                rows[f'cosk_{nm}_{n}'] = np.where(bci[:, k, kind] >= 0, key[np.maximum(bci[:, k, kind], 0)], -1)
                rows[f'ent_{nm}_{n}'] = be[:, k, kind]
                rows[f'entk_{nm}_{n}'] = np.where(bei[:, k, kind] >= 0, key[np.maximum(bei[:, k, kind], 0)], -1)
        df = pd.DataFrame(rows)
        for c, v in extra.items():
            df[c] = v
        df.to_parquet(f'{W}/search_{tag}.parquet', index=False)
        print(tag, len(qidx), 'done', time.time() - t0, flush=True)
        return df

    # ---------------- Q1/Q3 queries: timsTOF structures
    tims = meta[(meta.lib.isin([0, 9])) & np.isfinite(meta.precursor_mz)]
    sids0 = tims[tims.lib == 0].sid.unique(); sids9 = tims[tims.lib == 9].sid.unique()
    pick = set(rng.choice(sids0, size=int(sys.argv[1]) if len(sys.argv) > 1 else 3000, replace=False)) | set(sids9)
    tq = tims[tims.sid.isin(pick)]
    tq = tq.groupby('sid', group_keys=False).apply(lambda g: g.sample(min(6, len(g)), random_state=1))
    qi = tq.index.values
    extra = {'sid': tq.sid.values, 'lib': tq.lib.values, 'adduct': tq.adduct.values,
             'np': [k in np_keys for k in tq.key.values], 'qmode': tq['mode'].values}
    run(qi, 0, 'q1', extra)
    run(qi, 1, 'q3', extra)
    # ---------------- Q2: extlib queries
    e_idx = nT + np.arange(nE)
    run(e_idx, 2, 'q2', {'np': [k in np_keys for k in ex.key.values], 'elib': ex.lib.values, 'adduct': ex.adduct.values, 'dupg': ex.dupg.values})
    # ---------------- Q4: visible test, appended as extra index-free queries
    te = pd.read_parquet(f'{R}/data/test.parquet', columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode', 'adduct'])
    tm, ti, to = [], [], [0]
    for r in te.itertuples():
        m, v = clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        tm.append(m); ti.append(v); to.append(to[-1] + len(m))
    to2, tmz2, tcw2, tew2 = csr_weights_nb(np.array(to, np.int64), np.concatenate(tm), np.concatenate(ti), MAXP)
    tmode = np.where(te.ionization_mode.str.lower().str.startswith('pos'), 1, -1).astype(np.int8)
    res = run_queries(to2, tmz2, tcw2, tew2, te.precursor_mz.values.astype(np.float64), tmode, np.full(len(te), -7, np.int64),
                      np.full(len(te), -10 ** 12, np.int64), np.zeros(len(te), np.int64), off_all, mz_all, cw_all, ew_all,
                      prec_sorted, order, mode, key, dup, istims, src, NS, TOL, PPM)
    bc, bci, bcn, be, bei, ben, nwin, nsame = res
    rows = {'molecule_id': te.molecule_id.values, 'adduct': te.adduct.values, 'nwin': nwin}
    for k, n in enumerate(NS):
        for kind, nm in enumerate(['any', 'tr', 'ex']):
            rows[f'cos_{nm}_{n}'] = bc[:, k, kind]
            rows[f'cosk_{nm}_{n}'] = np.where(bci[:, k, kind] >= 0, key[np.maximum(bci[:, k, kind], 0)], -1)
            rows[f'ent_{nm}_{n}'] = be[:, k, kind]
            rows[f'entk_{nm}_{n}'] = np.where(bei[:, k, kind] >= 0, key[np.maximum(bei[:, k, kind], 0)], -1)
    pd.DataFrame(rows).to_parquet(f'{W}/search_q4.parquet', index=False)
    pd.Series(allkeys).to_frame('key').to_parquet(f'{W}/search_keys.parquet', index=False)
    # same-key reference availability for Q3 (non-timsTOF spectrum of the structure, same polarity, in 10 ppm)
    print('all done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
