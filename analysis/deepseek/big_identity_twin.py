"""Idea 3, near-twin test: does the store hold a *different* structure with the same formula that is
>= 0.9 Tanimoto from the truth? That is the population a re-ranker has to separate, and it makes a
lookup miss look like a ranking failure.

Definition, per the brief: same formula on the neutral parent (largest fragment, uncharged) and
Morgan r=2 / 2048-bit Tanimoto >= 0.9. A same-key structure is a *hit*, not a twin, so twin counts
exclude identical canonical InChIKey-14 (and hits are counted separately).

Windows:
  pool = every pool row whose canonical neutral-parent formula equals the truth's (exhaustive over
         the 710,701-row pool)
  tier = the 60 structures closest in mass inside the truth's +/-10 ppm window (capped; stated)

  py -3.14 -X utf8 analysis/deepseek/big_identity_twin.py -> work/big_identity_twin.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PC = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-pubchem-tier')
PPM = 10.0
DEPTH = 60
_T = {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _T['fp'] = rdMolStandardize.FragmentParent
    _T['unch'] = rdMolStandardize.Uncharger()
    e = rdMolStandardize.TautomerEnumerator()
    e.SetMaxTautomers(256)
    e.SetMaxTransforms(2000)
    _T['taut'] = e


def canon_mol(m):
    """canonical InChIKey-14 of an already-parsed neutral-parent mol."""
    from rdkit import Chem
    try:
        m = _T['taut'].Canonicalize(m)
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def prep(smi, keep_mol=False):
    """neutral parent -> (formula, morgan fp[, mol]) or None."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return None
    try:
        if m.GetNumAtoms() > 1:
            b = _T['fp'](m)
            if b is not None and b.GetNumAtoms() > 0:
                m = b
        m = _T['unch'].uncharge(m)
        f = rdMolDescriptors.CalcMolFormula(m)
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        return (f, fp, m) if keep_mol else (f, fp)
    except Exception:
        return None


def fp_txt(fp):
    from rdkit import DataStructs
    return DataStructs.BitVectToBinaryText(fp)


def fp_new(b):
    from rdkit import DataStructs
    return DataStructs.CreateFromBinaryText(b)


def ik_of(mol):
    from rdkit import Chem
    return Chem.MolToInchiKey(mol)[:14]


def _arr(name):
    p = os.path.join(PC, name)
    if p not in _T:
        _T[p] = np.load(p, mmap_mode='r')
    return _T[p]


def job(item):
    from rdkit import DataStructs
    key, mass, f_can, fp_b, ik_can, pool_smi, pool_ik = item
    fp_t = fp_new(fp_b)

    # ---- pool twins: formula-restricted by the caller, exhaustive within it.
    # "same compound" = the pool key (which is the canonical key) equals the truth's canonical key.
    n_p, best_p, ex_p, n_p_all = 0, 0.0, None, 0
    for s, ik in zip(pool_smi, pool_ik):
        r = prep(s)
        if r is None or r[0] != f_can:
            continue
        t = float(DataStructs.TanimotoSimilarity(fp_t, r[1]))
        if t >= 0.9:
            n_p_all += 1
            if ik != ik_can:
                n_p += 1
                if t > best_p:
                    best_p, ex_p = t, s

    # ---- tier twins: DEPTH closest by mass inside +/-PPM
    m_ = _arr('pc_mass.npy')
    lo = int(np.searchsorted(m_, mass * (1 - PPM / 1e6), 'left'))
    hi = int(np.searchsorted(m_, mass * (1 + PPM / 1e6), 'right'))
    n_t, best_t, ex_t, nwin, n_t_all = 0, 0.0, None, hi - lo, 0
    if hi > lo:
        idx = np.arange(lo, hi)
        if nwin > DEPTH:
            d = np.abs(np.asarray(m_[lo:hi], np.float64) - mass)
            idx = idx[np.argsort(d, kind='stable')[:DEPTH]]
        off, smi = _arr('pc_off.npy'), _arr('pc_smiles.npy')
        for i in idx:
            s = bytes(smi[off[i]:off[i + 1]]).decode('ascii', 'ignore')
            r = prep(s, keep_mol=True)
            if r is None or r[0] != f_can:
                continue
            t = float(DataStructs.TanimotoSimilarity(fp_t, r[1]))
            if t >= 0.9:
                n_t_all += 1
                # canonicalise only the hits, to tell "same compound" from "near twin"
                ck = canon_mol(r[2])
                if ck is None or ck != ik_can:
                    n_t += 1
                    if t > best_t:
                        best_t, ex_t = t, s
    return dict(key=key, pool_n=n_p, pool_n_all=n_p_all, pool_best=best_p, pool_ex=ex_p,
                tier_n=n_t, tier_n_all=n_t_all, tier_best=best_t, tier_ex=ex_t,
                tier_win=int(nwin))


def main():
    t0 = time.time()
    C = json.load(open(os.path.join(OUT, 'big_identity_canon.json')))
    T = pd.DataFrame(C['rows'])
    P = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                        columns=['key', 'smiles', 'formula'])
    P['key'] = P.key.astype(str)
    print('truths', len(T), 'pool rows', len(P), f'{time.time()-t0:.0f}s', flush=True)

    with Pool(8, initializer=_init) as pool:
        ptr = pool.map(prep, T.smi.tolist(), chunksize=8)
    T = T[[r is not None for r in ptr]].reset_index(drop=True)
    ptr = [r for r in ptr if r]
    T['formula_neutral'] = [r[0] for r in ptr]
    fps = [fp_txt(r[1]) for r in ptr]

    # pool side: candidate rows are those whose raw formula matches either the truth's raw formula or
    # the neutral-parent formula of the truth, so no pool canonicalisation is needed before job()
    forms = set(T.formula.dropna()) | set(T.formula_neutral.dropna())
    P = P[P.formula.isin(forms)].sort_values('formula')
    print('pool rows in the truth formula set', len(P), f'{time.time()-t0:.0f}s', flush=True)
    f_all = P.formula.values
    smi_all, key_all = P.smiles.tolist(), P.key.tolist()
    uniq, starts = np.unique(f_all, return_index=True)
    end = np.append(starts[1:], len(f_all))
    rng = dict(zip(uniq.tolist(), zip(starts.tolist(), end.tolist())))
    jobs, nrow, lens = [], 0, []
    for i, r in enumerate(T.itertuples()):
        rr = [rng[f] for f in (r.formula, r.formula_neutral) if f in rng]
        lo, hi = (min(x[0] for x in rr), max(x[1] for x in rr)) if rr else (0, 0)
        nrow += hi - lo
        lens.append(hi - lo)
        jobs.append((r.key, float(r.mass), r.formula_neutral, fps[i], r.ik_can,
                     smi_all[lo:hi], key_all[lo:hi]))
    print('pool candidate rows total', nrow, f'{time.time()-t0:.0f}s', flush=True)

    with Pool(8, initializer=_init) as pool:
        res = pool.map(job, jobs, chunksize=4)
    D = pd.DataFrame(res)
    print('tier done', f'{time.time()-t0:.0f}s', flush=True)

    meta = {r.key: (r.smi, r.smi_can) for r in T.itertuples()}
    fcan = {r.key: r.formula_neutral for r in T.itertuples()}
    hit = [r for r in D.itertuples() if r.pool_n or r.tier_n]
    out = dict(
        n=len(D), pool_formula_matched_rows=nrow,
        pool_median_formula_rows=float(np.median(lens)),
        pool_same_structure_ge_09=int((D.pool_n_all > 0).sum()),
        pool_same_structure_frac=float((D.pool_n_all > 0).mean()),
        pool_median_same_structure_rows=float(D.pool_n_all.median()),
        pool_twin_genuine=int((D.pool_n > 0).sum()),
        pool_twin_genuine_frac=float((D.pool_n > 0).mean()),
        pool_best_genuine_median=float(D.loc[D.pool_n > 0, 'pool_best'].median()) if (D.pool_n > 0).any() else None,
        tier_same_structure_ge_09=int((D.tier_n_all > 0).sum()),
        tier_twin_genuine=int((D.tier_n > 0).sum()),
        tier_twin_genuine_frac=float((D.tier_n > 0).mean()),
        tier_best_genuine_median=float(D.loc[D.tier_n > 0, 'tier_best'].median()) if (D.tier_n > 0).any() else None,
        tier_depth=DEPTH, tier_median_window=float(D.tier_win.median()),
        any_twin_genuine=int(((D.pool_n > 0) | (D.tier_n > 0)).sum()),
        any_twin_genuine_frac=float(((D.pool_n > 0) | (D.tier_n > 0)).mean()),
        rows=D.to_dict('records'),
        pairs=[dict(truth_key=r.key, truth_smi=meta[r.key][0], truth_smi_can=meta[r.key][1],
                    truth_formula=fcan[r.key], twin_smi=r.pool_ex or r.tier_ex,
                    twin_t=max(r.pool_best, r.tier_best),
                    where='pool' if r.pool_n else 'tier') for r in hit][:10],
    )
    json.dump(out, open(os.path.join(OUT, 'big_identity_twin.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k not in ('rows', 'pairs')}, indent=1), flush=True)
    for p in out['pairs']:
        print(' TWIN', p['truth_key'], p['truth_formula'], round(p['twin_t'], 3), p['where'])
        print('   truth', p['truth_smi'])
        print('   twin ', p['twin_smi'], flush=True)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
