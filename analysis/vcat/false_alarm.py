"""False-alarm rate of the Class-3 promotion guard.

Guard = exactly one catalog structure within 10 ppm of the precursor-derived neutral mass, drawn from the
*catalog-only* subset (absent from the PubChem tier, absent from the pipeline pool). If the guard is precise,
it fires only on molecules whose true structure is a catalog-only NP - exactly the Class-3 region no other
channel can reach. This measures the fire rate on 269,846 train molecules, whose truth is by construction in
the pool, so EVERY fire here is a false alarm.
"""
import numpy as np
import pandas as pd

T = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
CAT = r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet'
PPM = 10.0

SHIFT = {
    '[M+H]+': 1.007276466, '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468, '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H]-': -1.007276466,
    '[M-H2O-H]-': -1.007276466 - 18.01056468, '[M+CH2O2-H]-': -1.007276466 + 46.00547934,
    '[M+Cl]-': 34.969402,
}

tr = pd.read_parquet(T, columns=['inchikey14', 'adduct', 'precursor_mz'])
tr = tr[tr['precursor_mz'].notna() & tr['adduct'].isin(SHIFT)].reset_index(drop=True)
cat = pd.read_parquet(CAT)
shift = tr['adduct'].map(SHIFT).to_numpy(float)
neutral = tr['precursor_mz'].to_numpy(float) - shift
mols = tr['inchikey14'].to_numpy()

SUBSETS = {
    'all': cat,
    'not_in_pc': cat[cat.in_pc == 0],
    'catalog_only': cat[(cat.in_pc == 0) & (cat.in_pool == 0)],
    'not_in_pool': cat[cat.in_pool == 0],
}
for name, sub in SUBSETS.items():
    m = sub['mass'].to_numpy(float)
    ik = sub['ik14'].to_numpy()
    o = np.argsort(m, kind='mergesort')
    m, ik = m[o], ik[o]
    tol = np.maximum(neutral, 1.0) * PPM * 1e-6
    lo = np.searchsorted(m, neutral - tol, 'left')
    hi = np.searchsorted(m, neutral + tol, 'right')
    acc = {}
    for i in range(len(tr)):
        a, b = lo[i], hi[i]
        if b <= a:
            continue
        v = acc.setdefault(mols[i], set())
        v.update(ik[a:b].tolist())
    n_mol = tr['inchikey14'].nunique()
    fired = sum(1 for v in acc.values() if len(v) == 1)          # the guard: one distinct structure in the whole molecule
    multi = sum(1 for v in acc.values() if len(v) > 1)
    print(f'{name:14} structs={len(sub):6} molecules_with_candidate={len(acc):7}/{n_mol} '
          f'({100*len(acc)/n_mol:5.2f}%) unique_guard_fires={fired:6} ({100*fired/n_mol:5.2f}%) multi={multi:6}')
