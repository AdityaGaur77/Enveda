"""How many of the 400 hidden-test molecules have an EXACT copy in train.parquet?

Exact copy = same precursor_mz (1e-4), same adduct, identical ms2 m/z array.
That gives the structure of the test molecule directly from the competition's own train file.

Measures:
  - molecules with >=1 exact copy, and the structure each copy implies
  - whether different copies of the same molecule disagree (ambiguity)
  - how many of those structures are in our 710k candidate pool
  - the source library
"""
import pathlib, json, collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = ROOT / 'analysis' / 'deepseek' / 'work'

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
spec = [(str(r.molecule_id), float(r.precursor_mz), str(r.adduct), np.asarray(r.ms2_mzs, float))
        for r in te.itertuples(index=False)]
mols = sorted({s[0] for s in spec})
print('test spectra', len(spec), 'molecules', len(mols))

prec = np.array([s[1] for s in spec])
order = np.argsort(prec, kind='stable')
psort = prec[order]

found = collections.defaultdict(set)   # mid -> set of (smiles, key14, lib)
nrows = 0
pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
cols = ['normalized_smiles', 'inchikey14', 'ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs']
for batch in pf.iter_batches(batch_size=100_000, columns=cols):
    d = batch.to_pydict()
    tp = np.asarray(d['precursor_mz'], float)
    lo = np.searchsorted(psort, tp - 1e-4, 'left')
    hi = np.searchsorted(psort, tp + 1e-4, 'right')
    cand = np.flatnonzero(hi > lo)
    if not cand.size:
        continue
    ad, sm, ik, lb, mz = d['adduct'], d['normalized_smiles'], d['inchikey14'], d['ingest_lib'], d['ms2_mzs']
    for i in cand:
        for j in order[lo[i]:hi[i]]:
            mid = spec[j][0]
            if ad[i] != spec[j][2]:
                continue
            a = np.asarray(mz[i], float)
            b = spec[j][3]
            if a.size == b.size and a.size and np.allclose(a, b):
                found[mid].add((sm[i], ik[i], lb[i]))
                nrows += 1
    print('  batch done, molecules with copy so far:', len(found), flush=True)

print('\nmolecules with >=1 exact train copy:', len(found), '/', len(mols),
      f'= {len(found)/len(mols):.3f}')
print('total copy rows matched:', nrows)

multi = {m: v for m, v in found.items() if len({x[0] for x in v}) > 1}
print('molecules whose copies disagree on structure:', len(multi))
libs = collections.Counter()
for m, v in found.items():
    for _, _, l in v:
        libs[l] += 1
print('source libs of the copies:', libs.most_common())

# structure per molecule (majority by smiles)
rows = []
for m, v in found.items():
    c = collections.Counter(x[0] for x in v)
    smi, n = c.most_common(1)[0]
    key = next((x[1] for x in v if x[0] == smi), None)
    lib = collections.Counter(x[2] for x in v if x[0] == smi).most_common(1)[0][0]
    rows.append(dict(mid=m, smiles=smi, key14=key, lib=lib, n_copies=n,
                     n_structs=len(c)))
F = pd.DataFrame(rows)
pm = pd.read_parquet(ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
pool_key = set(pm.key.astype(str))
pool_smi = set(pm.smiles.astype(str))
F['in_pool'] = F.key14.isin(pool_key)
F['in_pool_smi'] = F.smiles.isin(pool_smi)
print(f'\ncopy structures in our 710k pool: by key {F.in_pool.sum()}/{len(F)}, by smiles {F.in_pool_smi.sum()}/{len(F)}')
print('by source lib:', F.lib.value_counts().to_dict())
F.to_parquet(W / 'r12_exact_copies.parquet', index=False)
print(F.head(20).to_string(index=False))
