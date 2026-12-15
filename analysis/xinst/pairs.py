"""Cross-instrument study, step 2: query spectra, 10 ppm windows, pair list, spectrum subset.

Query = up to 6 timsTOF spectra of the unit's main adduct (spread over CE values).
Index = all train.parquet spectra (work/cache, cleaned), same polarity, precursor within 10 ppm of the unit's
precursor, >= 3 peaks; the query molecule's OWN timsTOF spectra (any adduct) are removed; its other-instrument
spectra stay (= the true target); all other molecules stay (timsTOF included). At most 20 spectra per key.
Out: work/xinst/pairs.npz (u, q, c rows into the subset), work/xinst/sub.npz (subset CSR, top 150 peaks),
     work/xinst/qspec.parquet

py -3.11 -I -X utf8 analysis/xinst/pairs.py
"""
import time
import numpy as np
import pandas as pd

R = 'C:/Users/adity/Downloads/Enveda'
W = f'{R}/work/xinst'
PPM = 10.0
NQ = 6
PERKEY = 20
CAP = 150


def main():
    t0 = time.time()
    meta = pd.read_parquet(f'{R}/work/cache/spec_meta.parquet',
                           columns=['precursor_mz', 'mode', 'sid', 'lib', 'instr', 'ce_mean', 'collision_energy_orig_units',
                                    'adduct', 'n_clean'])
    st = pd.read_parquet(f'{R}/work/cache/train_structs.parquet', columns=['sid', 'key'])
    meta['key'] = st.set_index('sid').key.reindex(np.arange(st.sid.max() + 1)).values[meta.sid.values]
    keys = pd.Index(pd.unique(meta.key.values))
    meta['kid'] = keys.get_indexer(meta.key.values)
    U = pd.read_parquet(f'{W}/units.parquet')
    U['kid'] = keys.get_indexer(U.key.values)
    rng = np.random.default_rng(7)
    # query spectra
    T = meta[(meta.instr == 0) & (meta.n_clean >= 3) & meta.kid.isin(set(U.kid))]
    T = T.reset_index().rename(columns={'index': 'row'})
    um = U.set_index(['kid', 'adduct']).uid
    T['uid'] = um.reindex(pd.MultiIndex.from_arrays([T.kid, T.adduct])).values
    T = T[T.uid.notna()].copy(); T['uid'] = T.uid.astype(int)
    T['r'] = rng.random(len(T)); T['ceb'] = T.ce_mean.round()
    T = T.sort_values(['uid', 'ceb', 'r']); T['ci'] = T.groupby(['uid', 'ceb']).cumcount()
    T = T.sort_values(['uid', 'ci', 'r']).groupby('uid').head(NQ)
    print('query spectra', len(T), 'units', T.uid.nunique(), round(time.time() - t0), flush=True)
    # windows
    ok = meta.n_clean.values >= 3
    prec = meta.precursor_mz.values; mode = meta['mode'].values
    order = np.argsort(np.where(np.isfinite(prec) & ok, prec, 1e9), kind='mergesort')
    order = order[np.isfinite(prec[order]) & ok[order]]
    ps = prec[order]
    kidv = meta.kid.values; instr = meta.instr.values
    UQ, QQ, CC = [], [], []
    tg = T.groupby('uid')
    for uid, g in tg:
        p = float(np.median(g.precursor_mz)); md = int(g['mode'].iloc[0]); uk = int(g.kid.iloc[0])
        d = p * PPM * 1e-6
        lo, hi = np.searchsorted(ps, p - d), np.searchsorted(ps, p + d, side='right')
        c = order[lo:hi]
        c = c[(mode[c] == md) & ~((kidv[c] == uk) & (instr[c] == 0))]
        if len(c) == 0:
            continue
        # cap per key
        r = rng.random(len(c)); o = np.lexsort((r, kidv[c])); c = c[o]
        kk = kidv[c]; first = np.r_[0, np.flatnonzero(np.diff(kk)) + 1]
        rank = np.arange(len(c)) - np.repeat(first, np.diff(np.r_[first, len(c)]))
        c = c[rank < PERKEY]
        q = g.row.values
        UQ.append(np.repeat(uid, len(q) * len(c))); QQ.append(np.repeat(q, len(c))); CC.append(np.tile(c, len(q)))
    u = np.concatenate(UQ); q = np.concatenate(QQ); c = np.concatenate(CC)
    print('pairs', len(u), round(time.time() - t0), flush=True)
    # subset
    sub = np.unique(np.concatenate([q, c]))
    pos = np.full(len(meta), -1, np.int64); pos[sub] = np.arange(len(sub))
    off = np.load(f'{R}/work/cache/spec_off.npy'); mz = np.load(f'{R}/work/cache/spec_mz.npy', mmap_mode='r')
    it = np.load(f'{R}/work/cache/spec_it.npy', mmap_mode='r')
    so = [0]; SM = []; SI = []
    for x in sub:
        a, b = off[x], off[x + 1]
        m_, v_ = np.asarray(mz[a:b], np.float32), np.asarray(it[a:b], np.float32)
        if len(m_) > CAP:
            ix = np.sort(np.argpartition(-v_, CAP)[:CAP]); m_, v_ = m_[ix], v_[ix]
        v_ = v_ / v_.max()
        SM.append(m_); SI.append(v_); so.append(so[-1] + len(m_))
    sm = meta.iloc[sub]
    np.savez(f'{W}/sub.npz', row=sub, off=np.array(so, np.int64), mz=np.concatenate(SM), it=np.concatenate(SI),
             prec=sm.precursor_mz.values, instr=sm.instr.values, kid=sm.kid.values, lib=sm.lib.values,
             ce=sm.ce_mean.values, unit=pd.Categorical(sm.collision_energy_orig_units,
                                                       categories=['eV', 'NCE', 'V', 'unknown']).codes)
    np.savez(f'{W}/pairs.npz', u=u.astype(np.int32), q=pos[q].astype(np.int32), c=pos[c].astype(np.int32))
    T['qs'] = pos[T.row.values]
    T[['uid', 'row', 'qs', 'ce_mean', 'precursor_mz', 'kid']].to_parquet(f'{W}/qspec.parquet', index=False)
    pd.Series(keys).to_frame('key').to_parquet(f'{W}/keys.parquet', index=False)
    U.to_parquet(f'{W}/units.parquet', index=False)
    print('subset spectra', len(sub), 'done', round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
