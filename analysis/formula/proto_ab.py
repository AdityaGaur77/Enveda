"""Prototype + timing for steps A/B of the FORMULA cell (local dev only): formula join and same-formula universe."""
import time, json
import numpy as np, pandas as pd, pyarrow.parquet as pq

D = 'C:/Users/adity/Downloads/Enveda/data/'
ADD = {'[M+H]+': 1.007276466, '[M-H]-': -1.007276466, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 46.00548 - 1.007276466, '[M+Cl]-': 34.969402}

t0 = time.time()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
print('rdkit import', round(time.time() - t0, 1))
print(Chem.rdBase.rdkitVersion)

te = pq.read_table(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                                               'ms2_mzs', 'base_peak_intensity']).to_pandas()
te['molecule_id'] = te.molecule_id.astype(str)
te['num_peaks'] = te.ms2_mzs.map(len)
te['k'] = te.precursor_mz.round(4)
tr = pq.read_table(D + 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14',
                                                'precursor_mz', 'adduct', 'num_peaks',
                                                'base_peak_intensity']).to_pandas()
e = tr[tr.ingest_lib == 'enveda-180']
e = e.assign(k=e.precursor_mz.round(4))
print('enveda rows', len(e), 'load', round(time.time() - t0, 1))

struct = e.drop_duplicates('normalized_smiles')[['normalized_smiles', 'inchikey14']].reset_index(drop=True)
print('structures', len(struct))
t1 = time.time()
formes, masses = {}, {}
for smi in struct.normalized_smiles.tolist():
    m = Chem.MolFromSmiles(smi)
    formes[smi] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    masses[smi] = rdMolDescriptors.CalcExactMolWt(m) if m is not None else None
print('rdkit formula+mass for', len(struct), 'in', round(time.time() - t1, 1), 's; unparsed', sum(v is None for v in formes.values()))
struct['formula'] = struct.normalized_smiles.map(formes)
struct['mass'] = struct.normalized_smiles.map(masses)

t1 = time.time()
keys = ['k', 'adduct', 'num_peaks', 'base_peak_intensity']
hit = te[['spectrum_id', 'molecule_id', 'k', 'adduct', 'num_peaks', 'base_peak_intensity', 'precursor_mz']].merge(
    e[['k', 'adduct', 'num_peaks', 'base_peak_intensity', 'normalized_smiles', 'inchikey14']], on=keys, how='left')
print('join', round(time.time() - t1, 1), 's; hit rows', len(hit), 'null', int(hit.normalized_smiles.isna().sum()))
hit = hit[hit.normalized_smiles.notna()].copy()
hit['formula'] = hit.normalized_smiles.map(formes)
hit['mass'] = hit.normalized_smiles.map(masses)
hit['ppm'] = (hit.precursor_mz - (hit['mass'] + hit.adduct.map(ADD))) / (hit['mass'] + hit.adduct.map(ADD)) * 1e6
print('ppm quantiles', hit.ppm.abs().quantile([.5, .9, .99, 1.0]).round(2).to_dict())
ok = hit[hit.ppm.abs() < 5]
g = ok.groupby('molecule_id').formula.nunique()
print('molecules with a hit', ok.molecule_id.nunique(), 'unique formula', int((g == 1).sum()))
acc = {m: ok[ok.molecule_id == m].formula.iloc[0] for m in g.index[g == 1]}
print('accepted formulas', len(acc), 'distinct', len(set(acc.values())))

# universe
uni = struct[struct.formula.notna()]
by = {f: sub for f, sub in uni.groupby('formula')}
nf = [len(by.get(f, [])) for f in set(acc.values())]
print('same-formula universe per formula: median', float(np.median(nf)), 'p5', float(np.percentile(nf, 5)),
      'p75', float(np.percentile(nf, 75)), 'max', max(nf), 'total', int(sum(nf)))
# decoy excluded
dec = hit.groupby('spectrum_id').ink14.first() if False else hit.drop_duplicates('spectrum_id')
print('decoy unique per spectrum', dec.spectrum_id.nunique(), len(dec))
sizes = []
for m, f in acc.items():
    d = set(hit[hit.molecule_id == m].inchikey14)
    sizes.append(len(by[f]) - len(d))
print('after decoy drop: median', float(np.median(sizes)), 'total', int(sum(sizes)), 'min', min(sizes))
print('total time', round(time.time() - t0, 1))
