"""Offline: if a molecule's truth IS in the vendor catalog, does a mass-only lookup find it?
And how often does the catalog produce a confident (unique) candidate for molecules whose truth is NOT in the catalog
(i.e. the false-promotion risk of a rank-1 takeover)?

Uses train.parquet spectra (real precursor masses + real adducts, 2.54M rows, 275.8k molecules) and the vendor catalog.
"""
import numpy as np
import pandas as pd

T = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
CAT = r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet'
PPM = 10.0

SHIFT = {
    '[M+H]+': 1.007276466,
    '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468,
    '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218,
    '[M+K]+': 38.963158,
    '[M-H]-': -1.007276466,
    '[M-H2O-H]-': -1.007276466 - 18.01056468,
    '[M+CH2O2-H]-': -1.007276466 + 46.00547934,
    '[M+Cl]-': 34.969402,
}

tr = pd.read_parquet(T, columns=['inchikey14', 'adduct', 'precursor_mz'])
tr = tr[tr['precursor_mz'].notna() & tr['adduct'].isin(SHIFT)]
print('train rows usable', len(tr), 'molecules', tr['inchikey14'].nunique())

cat = pd.read_parquet(CAT, columns=['ik14', 'mass', 'cat', 'prio', 'in_train', 'in_pool'])
mass = cat['mass'].to_numpy(float)
ik = cat['ik14'].to_numpy()
order = np.argsort(mass, kind='mergesort')
mass, ik = mass[order], ik[order]
inpool = cat['in_pool'].to_numpy(np.int32)[order]
ikat = cat['cat'].to_numpy()[order]
print('catalog', len(cat), 'keys', len(set(ik)), 'mass range', mass.min(), mass.max())

shift = tr['adduct'].map(SHIFT).to_numpy(float)
neutral = tr['precursor_mz'].to_numpy(float) - shift
bits = np.round(neutral * 1e4).astype(np.int64)          # group identical neutral masses cheaply
mols = tr['inchikey14'].to_numpy()

# candidate accumulation per molecule: dict ik -> [votes, best_err]
votes = {}
lo_all, hi_all = [], []
for n, ppm in ((None, PPM),):
    tol = np.maximum(neutral, 1.0) * ppm * 1e-6
    lo = np.searchsorted(mass, neutral - tol, 'left')
    hi = np.searchsorted(mass, neutral + tol, 'right')
lo_all, hi_all = lo, hi

res = {}
for i in range(len(tr)):
    a, b = lo_all[i], hi_all[i]
    if b <= a:
        continue
    mol = votes.setdefault(mols[i], {})
    errs = np.abs(mass[a:b] - neutral[i])
    for j, err in zip(range(a, b), errs):
        k = ik[j]
        cur = mol.get(k)
        if cur is None:
            mol[k] = [1, err]
        else:
            cur[0] += 1
            if err < cur[1]:
                cur[1] = err
print('molecules with any candidate', len(votes), 'of', tr['inchikey14'].nunique())

catkey = set(ik)
poolmap = dict(zip(ik, inpool))

rows = []
for m, mol in votes.items():
    ranked = sorted(mol.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
    top = ranked[0][0]
    rows.append(dict(mol=m, n=len(ranked), top=top, top_votes=ranked[0][1][0],
                     truth_in_cat=m in catkey, correct=top == m,
                     second_votes=ranked[1][1][0] if len(ranked) > 1 else 0,
                     top_in_pool=int(poolmap.get(top, -1))))
df = pd.DataFrame(rows)
print(df.groupby('truth_in_cat').agg(mols=('mol', 'size'), top_correct=('correct', 'sum')).to_string())
for name, g in df.groupby('truth_in_cat'):
    print(f'\n== truth_in_cat={name} ({len(g)} molecules)')
    print('  #cands: med', int(g.n.median()), 'p90', int(g.n.quantile(.9)), 'max', int(g.n.max()))
    print('  top==truth', int(g.correct.sum()), f'{100*g.correct.mean():.1f}%')
    u = g[g.n == 1]
    print('  unique-candidate molecules', len(u), '| top==truth', int(u.correct.sum()),
          f'{100*u.correct.mean() if len(u) else 0:.1f}%')
    uv = g[(g.n == 1) & (g.top_in_pool == 0)]
    print('  unique AND candidate not in pool', len(uv), '| top==truth', int(uv.correct.sum()),
          f'{100*uv.correct.mean() if len(uv) else 0:.1f}%')
    m2 = g[(g.top_votes >= 2) & (g.top_votes >= 2 * g.second_votes.clip(lower=1))]
    print('  votes>=2 and >=2x runner-up', len(m2), '| top==truth', int(m2.correct.sum()),
          f'{100*m2.correct.mean() if len(m2) else 0:.1f}%')
df.to_parquet(r'C:\Users\adity\AppData\Local\Temp\opencode\train_cat_plan.parquet')
print('\nwrote train_cat_plan.parquet')
