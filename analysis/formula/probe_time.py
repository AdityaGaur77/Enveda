"""Timing probe: frag_rescore over the full same-formula enveda-180 universe for the 400 test molecules."""
import time, sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, 'C:/Users/adity/Downloads/Enveda/analysis/hardbench/vendor')
import frag_rescore as frag

D = 'C:/Users/adity/Downloads/Enveda/data/'
ADD = {'[M+H]+': 1.007276466, '[M-H]-': -1.007276466, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 46.00548 - 1.007276466, '[M+Cl]-': 34.969402}

t0 = time.time()
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
te = pq.read_table(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs',
                                               'ms2_normalized_intensities', 'ionization_mode',
                                               'base_peak_intensity']).to_pandas()
te['molecule_id'] = te.molecule_id.astype(str)
te['num_peaks'] = te.ms2_mzs.map(len)
te['k'] = te.precursor_mz.round(4)
tr = pq.read_table(D + 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'precursor_mz',
                                                'adduct', 'num_peaks', 'base_peak_intensity']).to_pandas()
e = tr[tr.ingest_lib == 'enveda-180'].assign(k=lambda d: d.precursor_mz.round(4))
struct = e.drop_duplicates('normalized_smiles')[['normalized_smiles', 'inchikey14']].reset_index(drop=True)
t1 = time.time()
forms, masses = {}, {}
for smi in struct.normalized_smiles.tolist():
    mol = Chem.MolFromSmiles(smi)
    forms[smi] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
    masses[smi] = rdMolDescriptors.CalcExactMolWt(mol) if mol is not None else None
print('rdkit', round(time.time() - t1, 1))
hit = te.merge(e[['k', 'adduct', 'num_peaks', 'base_peak_intensity', 'normalized_smiles', 'inchikey14']],
               on=['k', 'adduct', 'num_peaks', 'base_peak_intensity'], how='left')
hit = hit[hit.normalized_smiles.notna()]
hit['formula'] = hit.normalized_smiles.map(forms)
hit['mass'] = hit.normalized_smiles.map(masses)
hit['ppm'] = (hit.precursor_mz - (hit.mass + hit.adduct.map(ADD))) / (hit.mass + hit.adduct.map(ADD)) * 1e6
ok = hit[hit.ppm.abs() < 5]
acc = {m: g.formula.iloc[0] for m, g in ok.groupby('molecule_id') if g.formula.nunique() == 1}
struct['formula'] = struct.normalized_smiles.map(forms)
by = {f: sub[['normalized_smiles', 'inchikey14']].values.tolist() for f, sub in struct[struct.formula.notna()].groupby('formula')}
dec = {(m, g.inchikey14.iloc[0]) for m, g in hit.groupby('molecule_id') for _ in [0]}
decby = {m: set(g.inchikey14) for m, g in hit.groupby('molecule_id')}
uni = {}
for m, f in acc.items():
    uni[m] = [(s, k) for s, k in by.get(f, []) if k not in decby[m]]
print('universe total', sum(len(v) for v in uni.values()), 'molecules', len(uni))
tot = sum(len(v) for v in uni.values())

print('numba', frag.HAVE_NUMBA)
frag.warmup()
cache = {}
t2 = time.time()
done = 0
for m, g in te.groupby('molecule_id', sort=False):
    sp = [dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float),
               prec=float(r.precursor_mz), adduct=str(r.adduct), mode=1 if str(r.ionization_mode).lower().startswith('pos') else -1)
          for r in g.itertuples()]
    cands = [s for s, _ in uni.get(m, [])]
    sc = frag.score_molecule(sp, cands, cache=cache)
    done += len(cands)
    if m == 'x':
        pass
el = time.time() - t2
print('scored', done, 'candidates for', len(uni), 'molecules in', round(el, 1), 's -> per 26356:', round(el * 26356 / max(done, 1), 1))
print('total time', round(time.time() - t0, 1))
