"""AN_GEN probe 5: truth SMILES from the tier window (the bench's own convention)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(r'C:\Users\adity\Downloads\Enveda')
W = root / 'analysis/deepseek/work'
PC = root / 'ext/ahmedberatozer__casmi26-pubchem-tier'

wp = pd.read_parquet(W / 'big_depth_windows.parquet')
print('windows cols', wp.columns.tolist(), wp.shape)
print(wp.head(2).to_string())

pop = pd.read_parquet(W / 'big_depth_population.parquet')
mass = np.load(PC / 'pc_mass.npy', mmap_mode='r')
off = np.load(PC / 'pc_off.npy', mmap_mode='r')
buf = np.load(PC / 'pc_smiles.npy', mmap_mode='r')
ik = np.load(root / 'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy', mmap_mode='r')

found, multi = 0, 0
out = {}
for r in pop.itertuples(index=False):
    k, m = str(r.key), float(r.mass)
    tol = m * 10.0 * 1e-6
    lo = int(np.searchsorted(mass, m - tol, 'left'))
    hi = int(np.searchsorted(mass, m + tol, 'right'))
    hits = []
    for i in range(lo, hi):
        if ik[i].tobytes().decode('ascii', 'ignore') == k:
            o = int(off[i])
            e = int(off[i + 1]) if i + 1 < len(off) else len(buf)
            hits.append(buf[o:e].tobytes().decode('ascii', 'ignore'))
    if hits:
        found += 1
        out[k] = hits[0]
        if len(hits) > 1:
            multi += 1
print('truth smiles found in tier window:', found, '/', len(pop), '| keys with >1 row:', multi)
pd.Series(out).to_csv(W / 'an_gen_truth_smiles.csv', header=['smiles'], index_label='key')
print('saved', W / 'an_gen_truth_smiles.csv', 'sample:', list(out.items())[:2])
