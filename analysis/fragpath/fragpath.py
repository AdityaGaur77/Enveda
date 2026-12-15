"""Pairwise fragmentation-path test on the hard bench (top-1 vs top-2 same-formula pairs of the strongest baseline).

For each pair (baseline rank-1 r1, rank-2 r2; truth is one of them; same formula) of a molecule that has separate
single-CE spectra at >= 2 energies for one adduct, both candidates get:
  * fragment graph: all pieces after <= 2 bond cleavages, KEEPING the atom set (bitmask) and the fewest cleavages k.
  * per-peak explanations (same matching as MetFrag-lite: neutral piece + dh*H + carrier, tol 0.005, dh -2..+3).
  * cross-energy links: peak p in a lower-CE spectrum explained by a proper fragment F1, peak c (lighter) in a
    higher-CE spectrum explained by F2 with atoms(F2) strict subset of atoms(F1). Link credit = credit(F1)*credit(F2)
    (credit 1 for k<=1, 0.6 for k=2 = cleavage penalty). Pair weight sqrt(I_p * I_c); 'rise' variant only counts c
    whose relative intensity grows from the low to the high CE.
Modes: real; 'lnk' = atom sets permuted among fragments of the same k (masses, k kept; subset relation randomized),
3 seeds; 'ce' = energy labels permuted within the molecule (non-identity permutation), 3 seeds.
Control (1) features: MetFrag-lite score (vendor frag_rescore, default cfg) on the same spectra, and the per-peak
'explained by one candidate only' intensity difference.

Inputs (read-only): work/hardbench/{bench_hard,bench_hard_spectra,bench_hard_mols}.parquet,
                    work/siteloc/baseline.parquet (A = LGBM nn_ens+pop+RR8/MetFrag feats, OOF; fold = scaffold group)
Output: work/fragpath/feats[_pilot].parquet (one row per pair)

work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/fragpath/fragpath.py [--limit 200] [--procs 14]
"""
import argparse
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
sys.path.insert(0, f'{ROOT}/analysis/hardbench/vendor')
import frag_rescore as frag  # noqa: E402

HB = f'{ROOT}/work/hardbench'
OUT = f'{ROOT}/work/fragpath'
TOL = 0.005
HSH = tuple(range(-2, 4))
TOPN = 30          # peaks per spectrum (by intensity)
RELMIN = 0.01      # min relative intensity
MAXCE = 5
W2 = 0.6
NSEED = 3


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
def frag_graph(smi, max_bonds_2=100):
    """(masses, masks, ks, full_mask): unique atom-set fragments after <=2 cleavages (incl. intact molecule, k=0)."""
    g = frag.mol_graph(smi)
    if g is None:
        return None
    w, ea, eb, _ = g
    n, nb = len(w), len(ea)
    ea, eb = [int(x) for x in ea], [int(x) for x in eb]
    full = (1 << n) - 1
    best = {full: 0}

    def comps(removed):
        par = list(range(n))

        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        nc = n
        for e in range(nb):
            if e in removed:
                continue
            ra, rb = f(ea[e]), f(eb[e])
            if ra != rb:
                par[ra] = rb
                nc -= 1
        if nc < 2:
            return None
        m = {}
        for a in range(n):
            r = f(a)
            m[r] = m.get(r, 0) | (1 << a)
        return m.values()

    for i in range(nb):
        cs = comps({i})
        if cs:
            for mk in cs:
                if best.get(mk, 9) > 1:
                    best[mk] = 1
    if nb <= max_bonds_2:
        for i in range(nb):
            for j in range(i + 1, nb):
                cs = comps({i, j})
                if cs:
                    for mk in cs:
                        if mk not in best:
                            best[mk] = 2
    masks = list(best.keys())
    ks = np.array([best[m] for m in masks], np.int8)
    wl = w.tolist()
    mass = np.array([sum(wl[a] for a in range(n) if (m >> a) & 1) for m in masks])
    o = np.argsort(mass, kind='stable')
    return mass[o], [masks[i] for i in o], ks[o], full


def prep_spec(s):
    mz = np.asarray(s['mz'], float); it = np.asarray(s['it'], float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    it = it / it.max()
    keep = it >= RELMIN
    mz, it = mz[keep], it[keep]
    o = np.argsort(-it)[:TOPN]
    mz, it = mz[o], it[o]
    shifts = np.array([car + dh * frag.H for car in frag._carriers(s['adduct'], s['mode']) for dh in HSH])
    return dict(mz=mz, it=it, shifts=shifts, ce=s['ce'], prec=s['prec'], raw_mz=np.asarray(s['mz'], float)[ok],
                raw_it=(np.asarray(s['it'], float)[ok] / np.asarray(s['it'], float)[ok].max()))


def explain(fg, sp):
    """per peak: list of fragment indices whose mass matches (any shift)."""
    mass = fg[0]
    out = []
    for m in sp['mz']:
        q = m - sp['shifts']
        a = np.searchsorted(mass, q - TOL, 'left'); b = np.searchsorted(mass, q + TOL, 'right')
        idx = set()
        for x, y in zip(a, b):
            idx.update(range(x, y))
        out.append(sorted(idx))
    return out


def intensity_at(sp, mz):
    d = np.abs(sp['raw_mz'] - mz)
    j = d <= TOL * 2
    return float(sp['raw_it'][j].max()) if j.any() else 0.0


def credit(k):
    return 1.0 if k <= 1 else W2


def peak_credit(ex, ks):
    return np.array([max((credit(ks[i]) for i in e), default=0.0) for e in ex])


def link_table(fg, masks, specs, exps):
    """dict (i, j, pi, ci) -> link credit (0 if not linked) for all cross-energy (p lower CE, c lighter at higher CE)."""
    ks, full = fg[2], fg[3]
    out = {}
    m = len(specs)
    for i in range(m):
        for j in range(i + 1, m):
            si, sj = specs[i], specs[j]
            for pi in range(len(si['mz'])):
                F1 = [(masks[f], credit(ks[f])) for f in exps[i][pi] if masks[f] != full]
                for ci in range(len(sj['mz'])):
                    if sj['mz'][ci] >= si['mz'][pi] - 1.0:
                        continue
                    best = 0.0
                    if F1:
                        for f2 in exps[j][ci]:
                            m2, c2 = masks[f2], credit(ks[f2])
                            if c2 * 1.0 <= best:
                                continue
                            for m1, c1 in F1:
                                if m1 != m2 and (m2 & ~m1) == 0:
                                    v = c1 * c2
                                    if v > best:
                                        best = v
                                        if best >= 1.0:
                                            break
                            if best >= 1.0:
                                break
                    out[(i, j, pi, ci)] = best
    return out


def pair_weights(specs):
    """(i,j,pi,ci) -> (w, rising)"""
    W = {}
    m = len(specs)
    for i in range(m):
        for j in range(i + 1, m):
            si, sj = specs[i], specs[j]
            for pi in range(len(si['mz'])):
                for ci in range(len(sj['mz'])):
                    if sj['mz'][ci] >= si['mz'][pi] - 1.0:
                        continue
                    w = float(np.sqrt(si['it'][pi] * sj['it'][ci]))
                    rise = sj['it'][ci] > intensity_at(si, sj['mz'][ci])
                    W[(i, j, pi, ci)] = (w, rise)
    return W


def feats_for(fgA, fgB, masksA, masksB, specs):
    """difference features (A minus B) for one ordering of the spectra."""
    exA = [explain(fgA, s) for s in specs]; exB = [explain(fgB, s) for s in specs]
    LA = link_table(fgA, masksA, specs, exA); LB = link_table(fgB, masksB, specs, exB)
    W = pair_weights(specs)
    pcA = [peak_credit(e, fgA[2]) for e in exA]; pcB = [peak_credit(e, fgB[2]) for e in exB]
    den = sum(w for w, _ in W.values()) + 1e-9
    denr = sum(w for w, r in W.values() if r) + 1e-9
    o = dict(L_all=0.0, L_rise=0.0, L_dist=0.0, L_both=0.0, n_pairs=len(W))
    for key, (w, r) in W.items():
        a, b = LA[key], LB[key]
        i, j, pi, ci = key
        o['L_all'] += w * (a - b)
        if r:
            o['L_rise'] += w * (a - b)
        o['L_dist'] += w * (a * (b == 0) - b * (a == 0))
        if pcA[i][pi] > 0 and pcB[i][pi] > 0 and pcA[j][ci] > 0 and pcB[j][ci] > 0:   # both explain both peaks
            o['L_both'] += w * (a - b)
    o['L_all'] /= den; o['L_dist'] /= den; o['L_both'] /= den; o['L_rise'] /= denr
    return o


def perm_masks(fg, rng):
    masks, ks, full = fg[1], fg[2], fg[3]
    new = list(masks)
    for k in (1, 2):
        ix = np.flatnonzero(ks == k)
        p = rng.permutation(ix)
        for a, b in zip(ix, p):
            new[a] = masks[b]
    return new


def control1(smA, smB, fgA, fgB, specs, raw_specs):
    sc = frag.score_molecule(raw_specs, [smA, smB])
    o = dict(mf=(sc[0] - sc[1]) if None not in sc else np.nan)
    d = 0.0
    for s in specs:
        ea, eb = explain(fgA, s), explain(fgB, s)
        ca, cb = peak_credit(ea, fgA[2]), peak_credit(eb, fgB[2])
        it = s['it'] / s['it'].sum()
        d += float((it * (ca * (cb == 0) - cb * (ca == 0))).sum())
    o['pk_dist'] = d / len(specs)
    return o


# ----------------------------------------------------------------------------------------------------------------
def job(args):
    r, specs_raw = args
    t0 = time.time()
    fgA, fgB = frag_graph(r['smA']), frag_graph(r['smB'])
    out = dict(mid=r['mid'])
    if fgA is None or fgB is None:
        out['ok'] = False
        return out
    specs = [prep_spec(s) for s in specs_raw]
    specs = [s for s in specs if s is not None]
    specs.sort(key=lambda s: s['ce'])
    out['ok'] = len(specs) >= 2
    if not out['ok']:
        return out
    out.update(control1(r['smA'], r['smB'], fgA, fgB, specs, specs_raw))
    out.update(feats_for(fgA, fgB, fgA[1], fgB[1], specs))
    rng = np.random.default_rng(zlib.crc32(r["mid"].encode()))
    for s in range(NSEED):
        o = feats_for(fgA, fgB, perm_masks(fgA, rng), perm_masks(fgB, rng), specs)
        out.update({f'{k}__lnk{s}': v for k, v in o.items() if k.startswith('L_')})
    m = len(specs)
    for s in range(NSEED):
        while True:
            p = rng.permutation(m)
            if (p != np.arange(m)).any():
                break
        sh = [dict(specs[i]) for i in range(m)]
        ces = [specs[i]['ce'] for i in p]
        for x, c in zip(sh, ces):
            x['ce'] = c
        sh.sort(key=lambda x: x['ce'])
        o = feats_for(fgA, fgB, fgA[1], fgB[1], sh)
        out.update({f'{k}__ce{s}': v for k, v in o.items() if k.startswith('L_')})
    out['n_frag_A'], out['n_frag_B'] = len(fgA[1]), len(fgB[1])
    out['secs'] = time.time() - t0
    return out


def build_pairs():
    B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet')
    C = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'pid', 'formula', 'smiles'])
    B = B.merge(C, on=['mid', 'pid'])
    S = pd.read_parquet(f'{HB}/bench_hard_spectra.parquet')
    S = S.dropna(subset=['ce'])
    S['ce_r'] = S.ce.round(1)
    S['npk'] = S.mz.map(len)
    rows, spec = [], {}
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}
    for mid, g in B.groupby('mid', sort=False):
        o = np.argsort(-g.A.values, kind='stable')
        y = g.is_truth.values
        rk = int(np.flatnonzero(y[o])[0]) + 1
        if rk > 2 or len(o) < 2:
            continue
        a, b = g.iloc[o[0]], g.iloc[o[1]]
        if a.formula != b.formula or mid not in Sg:
            continue
        s = Sg[mid]
        nce = s.groupby('adduct').ce_r.nunique()
        nce = nce[nce >= 2]
        if not len(nce):
            continue
        pref = {'[M+H]+': 2, '[M-H]-': 1}
        add = max(nce.index, key=lambda x: (nce[x], pref.get(x, 0)))
        ss = s[s.adduct == add].sort_values('npk', ascending=False).drop_duplicates('ce_r').sort_values('ce_r')
        if len(ss) > MAXCE:
            ix = np.unique(np.round(np.linspace(0, len(ss) - 1, MAXCE)).astype(int))
            ss = ss.iloc[ix]
        spec[mid] = [dict(mz=np.asarray(x.mz, float), it=np.asarray(x.it, float), prec=float(x.prec), adduct=x.adduct,
                          mode=1 if str(x.mode).lower() == 'positive' else -1, ce=float(x.ce_r)) for x in ss.itertuples()]
        rows.append(dict(mid=mid, stratum=g.stratum.iloc[0], fold=int(g.fold.iloc[0]), truth_rank=rk, n_list=len(g),
                         pidA=int(a.pid), pidB=int(b.pid), smA=a.smiles, smB=b.smiles, gapA=float(a.A - b.A),
                         adduct=add, n_ce=len(ss), ces=','.join(str(c) for c in ss.ce_r)))
    return pd.DataFrame(rows), spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--procs', type=int, default=14)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    P, spec = build_pairs()
    log('pairs', len(P), P.groupby(['stratum', 'truth_rank']).size().to_dict())
    if a.limit:
        P = P.sample(n=min(a.limit, len(P)), random_state=0).reset_index(drop=True)
    jobs = [(r, spec[r['mid']]) for r in P.to_dict('records')]
    res = []
    with Pool(a.procs) as pool:
        for n, o in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            res.append(o)
            if (n + 1) % 50 == 0:
                log(n + 1, 'done; median secs', np.median([x.get('secs', 0) for x in res]))
    F = P.merge(pd.DataFrame(res), on='mid')
    tag = '_pilot' if a.limit else ''
    F.to_parquet(f'{OUT}/feats{tag}.parquet', index=False)
    log('wrote', len(F), f'{OUT}/feats{tag}.parquet')


if __name__ == '__main__':
    main()
