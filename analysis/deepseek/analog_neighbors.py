"""MS2Query-style analog retrieval for the big_depth population.

For each of the 100 held-out timsTOF class-3 truths, take up to 3 spectra of the main
adduct ([M+H]+ then [M-H]- then the most common), search the whole train.parquet library
(work/siteloc/lib.npz: 1.07 M spectra / 268.8 k keys, any mass / ANY adduct), and keep the
top-K library keys by exact modified cosine. The query's own InChIKey-14 and any tautomer /
stereo variant of it (canonical re-key) are excluded.

Prefilter: binned (0.1 Da) fragment cosine + neutral-loss cosine over all library spectra.
Exact: modified cosine, tol 0.02 Da, greedy one-to-one, precursor shift allowed (any mass).

Output work/analog_neighbors.parquet: one row per (query key, neighbour rank) with the
neighbour library key, SMILES, modified cosine, matched peaks, precursor delta, query spec.

Run: py -3.14 -X utf8 analysis/deepseek/analog_neighbors.py [--n N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
LIB = ROOT / "work/siteloc/lib.npz"
KEYS = ROOT / "work/siteloc/keys.parquet"
WORK = ROOT / "analysis/deepseek/work"
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-',
           '[M-2H2O+H]+', '[M-H2O-H]-']
NB = 25000
NL_MAX = 400.0
TOL = 0.02
PRE = 300
TOPN = 30
KEEP = 60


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


def build_features_arrays(off, mz, w, prec, n):
    """Vectorised CSR fragment (0.1 Da) and neutral-loss matrices for n spectra."""
    lens = np.diff(np.asarray(off, np.int64))
    rows = np.repeat(np.arange(n, dtype=np.int64), lens)
    mz = np.asarray(mz, np.float64)
    w = np.asarray(w, np.float32)
    bins = np.minimum((mz * 10).astype(np.int64), NB - 1)
    F = sp.csr_matrix((w, (rows, bins)), shape=(n, NB), dtype=np.float32)
    pr = np.repeat(np.asarray(prec, np.float64), lens)
    nl = pr - mz
    k = nl < NL_MAX
    N = sp.csr_matrix((w[k], (rows[k], (nl[k] * 10).astype(np.int64))), shape=(n, int(NL_MAX * 10) + 1),
                      dtype=np.float32)
    nn = np.sqrt(np.asarray(N.multiply(N).sum(1)).ravel()); nn[nn == 0] = 1
    N = sp.diags(1 / nn).dot(N).tocsr()
    return F, N


def build_features_lists(mzl, wl, precl):
    n = len(mzl)
    off = np.zeros(n + 1, np.int64)
    off[1:] = np.cumsum([len(a) for a in mzl])
    return build_features_arrays(off, np.concatenate(mzl), np.concatenate(wl), np.asarray(precl, np.float64), n)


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="analog_neighbors.parquet")
    a = ap.parse_args()
    t0 = time.time()

    L = np.load(LIB)
    lk, la, lp, off, lmz, lw = L['key'], L['adduct'], L['prec'], L['off'], L['mz'], L['w']
    n_spec = len(lk)
    K = pd.read_parquet(KEYS)
    kstr = K.key.astype(str).values
    ksmi = K.smiles.values
    assert len(kstr) == int(lk.max()) + 1, (len(kstr), lk.max())
    kidx = {k: i for i, k in enumerate(kstr)}
    print("library spectra", n_spec, "keys", len(kstr), flush=True)

    mzl = None
    print("building library features", round(time.time() - t0), "s", flush=True)
    LF, LN = build_features_arrays(off, lmz, lw, lp, n_spec)
    LFt, LNt = LF.T.tocsr(), LN.T.tocsr()
    print("features built", round(time.time() - t0), "s  nnz", LF.nnz, LN.nnz, flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp_all = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    if a.n:
        pop = pop.head(a.n)
    by = {}
    for r in sp_all.itertuples(index=False):
        by.setdefault(str(r.inchikey14), []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=float(r.precursor_mz),
            adduct=str(r.adduct), instrument_type=str(r.instrument_type), collision_energy=r.collision_energy_ev))
    print("query molecules", len(pop), flush=True)

    rows_out = []
    for i, r in enumerate(pop.itertuples(index=False)):
        key = str(r.key)
        san = str(r.sanpier_key)
        g = by.get(key, [])
        if not g:
            print("no spectra", key, flush=True)
            continue
        # main adduct: [M+H]+ then [M-H]- then most common
        adc = pd.Series([x["adduct"] for x in g]).value_counts()
        if '[M+H]+' in adc.index:
            ad = '[M+H]+'
        elif '[M-H]-' in adc.index:
            ad = '[M-H]-'
        else:
            ad = adc.index[0]
        qs = [x for x in g if x["adduct"] == ad]
        qs = sorted(qs, key=lambda x: -len(x["mzs"]))[:3]
        q = []
        for x in qs:
            mz, w = prep(x["mzs"], x["intensities"], x["precursor_mz"])
            if len(mz) >= 3:
                q.append((mz, w, x["precursor_mz"], x["adduct"]))
        if not q:
            continue
        tk = kidx.get(key, -1)
        QF, QN = build_features_lists([z[0] for z in q], [z[1] for z in q], [z[2] for z in q])
        Sc = (QF @ LFt).toarray() + (QN @ LNt).toarray()
        # own group excluded everywhere
        if tk >= 0:
            Sc[:, lk == tk] = -1
        best = {}
        for qi in range(len(q)):
            s = Sc[qi]
            top = np.argpartition(-s, PRE)[:PRE]
            top = top[s[top] > 0]
            mzq, wq, pq, adq = q[qi]
            for j in top:
                j = int(j)
                sc, nm = modcos(mzq, wq, pq, lmz[off[j]:off[j + 1]], lw[off[j]:off[j + 1]], lp[j], TOL)
                kid = int(lk[j])
                if kid not in best or sc > best[kid][0]:
                    best[kid] = (float(sc), int(nm), float(pq - lp[j]), adq)
        if not best:
            print("no analog", key, flush=True)
            continue
        order = sorted(best, key=lambda k: (-best[k][0], k))
        # canonical re-key: drop tautomer/stereo variants of the truth
        kept = []
        for kid in order:
            smi = ksmi[kid]
            if skey(smi) == san:
                continue
            kept.append(kid)
            if len(kept) >= KEEP:
                break
        for rk, kid in enumerate(kept, 1):
            sc, nm, delta, adq = best[kid]
            rows_out.append(dict(key=key, sanpier_key=san, prank=rk, libkey=kstr[kid],
                                 modcos=sc, nmatch=nm, delta=delta, qadduct=adq,
                                 libadduct=ADDUCTS[int(la[kid])] if int(la[kid]) < len(ADDUCTS) else '',
                                 smiles=ksmi[kid]))
        if (i + 1) % 10 == 0:
            print(i + 1, "/", len(pop), "kept", len(kept), "best", order[0], round(best[order[0]][0], 3),
                  round(time.time() - t0), "s", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_parquet(WORK / a.out)
    print("rows", len(df), "molecules", df.key.nunique(), "with >=1 neighbor", df.key.nunique(), "/", len(pop))
    print(df.groupby("prank").modcos.describe().head(12).to_string())
    print("top-1 modcos quantiles", df[df.prank == 1].modcos.quantile([0, .1, .25, .5, .75, .9, 1]).to_dict())
    print("wall", round(time.time() - t0), "s ->", WORK / a.out)


if __name__ == "__main__":
    main()
