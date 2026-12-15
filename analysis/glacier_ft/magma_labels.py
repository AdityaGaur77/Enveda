"""MAGMa-style fragment labels for the GLACIER fine-tune v3 (trains the breakpoint / fragment decoder too).

For each structure of work/glacier_ft_data2/train_items.parquet: GLACIER canonical SMILES (gl_runner.canon), the
ms-pred FragmentEngine (max_tree_depth 2: 0.13 s per structure vs 1.5 s at depth 3; explains ~85% of the intensity vs
~92%), fragment masses with hydrogen shifts. For each spectrum: its top TOPK peaks are matched to fragment ion masses
(fragment + adduct shift, tolerance max(20 ppm, 0.005 Da)); each matched peak keeps its lowest-score fragment (fewest /
cheapest broken bonds, = MAGMa). Output work/glacier_ft_data2/magma.parquet: row (spectrum id = train_items.row),
canon (the exact SMILES the fragment bit masks refer to; the kernel must use it as is, not re-canonicalise),
frags (fragment ints as decimal strings; bit i = atom i of `canon`), explained (intensity share of the top peaks).

python analysis/glacier_ft/magma_labels.py [--limit N]
"""
import os, sys, time, types, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/work/glacier_ft_data2'
G = f'{ROOT}/ext/ahmedberatozer__casmi26-glacier'
DEPTH, TOPK, PPM, MIN_TOL = 2, 64, 20.0, 0.005
_W = {}


def _init():
    sys.path.insert(0, G)
    import gl_runner as GR
    GR.setup_env(types.SimpleNamespace(pkg=G, site='none', wheels=None, any_rdkit=True), lambda *a: None)
    import ms_pred.common.chem_utils as cu
    from ms_pred.magma import fragmentation as FR
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _W.update(GR=GR, cu=cu, FR=FR)


def _label(job):
    """job = (smiles, [(row, adduct, mz, it), ...]) -> [(row, canon, [frag str], explained)]"""
    GR, cu, FR = _W['GR'], _W['cu'], _W['FR']
    smi, items = job
    try:
        c = GR.canon(smi)
        if c is None:
            return []
        e = FR.FragmentEngine(c, max_tree_depth=DEPTH, mol_str_type='smiles', mol_str_canonicalized=True)
        e.generate_fragments()
        _, fints, _, masses, scores = e.get_frag_masses()
    except Exception:
        return []
    out = []
    for row, adduct, mz, it in items:
        try:
            ion = masses + cu.ion2mass[adduct] + (-cu.ELECTRON_MASS if cu.is_positive_adduct(adduct) else cu.ELECTRON_MASS)
            o = np.argsort(ion, kind='stable'); ion_s, fi_s, sc_s = ion[o], fints[o], scores[o]
            mz = np.asarray(mz, float); it = np.asarray(it, float)
            top = np.argsort(-it, kind='stable')[:TOPK]
            keep, expl = {}, 0.0
            for p in top:
                tol = max(mz[p] * PPM * 1e-6, MIN_TOL)
                lo, hi = np.searchsorted(ion_s, mz[p] - tol), np.searchsorted(ion_s, mz[p] + tol)
                if hi > lo:
                    j = lo + int(np.argmin(sc_s[lo:hi]))
                    keep[int(fi_s[j])] = True
                    expl += it[p]
            out.append((int(row), c, [str(f) for f in keep], float(expl / max(it[top].sum(), 1e-12))))
        except Exception:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    t0 = time.time()
    df = pd.read_parquet(f'{D}/train_items.parquet', columns=['row', 'smiles', 'adduct', 'mz', 'it'])
    groups = list(df.groupby('smiles', sort=False))
    if a.limit:
        groups = groups[:a.limit]
    jobs = [(s, list(zip(g.row.values, g.adduct.values, g.mz.values, g.it.values))) for s, g in groups]
    print('structures', len(jobs), 'spectra', sum(len(j[1]) for j in jobs), flush=True)
    res = []
    with Pool(a.procs, initializer=_init) as p:
        for n, r in enumerate(p.imap_unordered(_label, jobs, chunksize=32)):
            res += r
            if n % 10000 == 0:
                print('structures done', n, 'labelled spectra', len(res), f'{time.time() - t0:.0f}s', flush=True)
    out = pd.DataFrame(res, columns=['row', 'canon', 'frags', 'explained'])
    out.to_parquet(f'{D}/magma{"_test" if a.limit else ""}.parquet', index=False)
    nf = out.frags.map(len)
    print('labelled spectra', len(out), 'of', len(df), '| frags per spectrum median', int(nf.median()),
          '| explained median', round(float(out.explained.median()), 3), '| no fragment', int((nf == 0).sum()),
          f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
