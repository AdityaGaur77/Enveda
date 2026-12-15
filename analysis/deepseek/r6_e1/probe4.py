import json, sys, collections
import pandas as pd
import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'

# --- panel keys vs sanpier split (LEAK check) ---
panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
mo = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
split = dict(zip(mo.key, mo.split))
pk = [str(x) for x in panel.molecule]
insplit = [split.get(k) for k in pk]
print('panel keys total:', len(pk))
print('in sanpier manifest:', sum(x is not None for x in insplit))
print('of those, split:', collections.Counter(insplit))
missing = [k for k, s in zip(pk, insplit) if s is None]
print('missing from manifest (never in train.parquet?):', len(missing), missing[:5])

# --- panel spectra from train.parquet with CE ---
cols = ['inchikey14', 'spectrum_id', 'ionization_mode', 'adduct', 'precursor_mz',
        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks']
import pyarrow.parquet as pq
f = pq.ParquetFile(f'{ROOT}/data/train.parquet')
names = f.schema_arrow.names
print('\ntrain.parquet columns:', names)
pkset = set(pk)
frames = []
for batch in f.iter_batches(batch_size=200000, columns=cols):
    df = batch.to_pandas()
    hit = df[df.inchikey14.isin(pkset)]
    if len(hit):
        frames.append(hit)
pspec = pd.concat(frames, ignore_index=True)
print('panel spectra rows in train.parquet:', len(pspec), 'molecules:', pspec.inchikey14.nunique())

# group multiplicity with the E1 rule's own condition function
src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
start = src.index('def _finite_number')
end = src.index('def e1_pool')
ns = {'math': __import__('math'), 're': __import__('re'), 'statistics': __import__('statistics')}
exec(src[start:end], ns)
_condition = ns['_condition']

rows = []
for mid, g in pspec.groupby('inchikey14', sort=False):
    conds = collections.Counter()
    for r in g.to_dict('records'):
        c = _condition(r)
        conds[c] += 1
    nvalid = sum(1 for c in conds if c is not None)
    rows.append((mid, len(g), nvalid, len(conds) - (None in conds)))
ng = [r[2] for r in rows]
print('panel: spectra per molecule dist:', collections.Counter(r[1] for r in rows))
print('panel: valid E1 groups per molecule dist:', collections.Counter(ng))
print('panel molecules with >=2 valid groups:', sum(1 for x in ng if x >= 2), '/', len(rows))

# --- main_candidates scenarios ---
mc = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet')
print('\nscenarios:', mc.scenario.value_counts().to_dict())
s = mc[mc.scenario == mc.scenario.value_counts().idxmax()]
print('per-molecule rows:', s.groupby('molecule').size().describe().to_dict())
print('same-formula rival availability: (formula of truth vs candidates)')
truth_f = s[s.is_truth.astype(bool)].set_index('molecule').formula.to_dict()
s['is_truth'] = s.is_truth.astype(bool)
cnt = 0
for mid, g in list(s.groupby('molecule')):
    tf = truth_f.get(mid)
    if tf and (g.formula == tf).sum() >= 2:
        cnt += 1
print('molecules with >=1 same-formula non-truth candidate:', cnt, '/', s.molecule.nunique())
