"""Scratch probe 2: instrument_type x lib, panel schema. Not part of the deliverable."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
PANEL = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark', 'panel.parquet')
TEST = os.path.join(ROOT, 'data', 'test.parquet')

pf = pd.read_parquet(TRAIN, columns=['ingest_lib', 'instrument_type', 'ionization_mode', 'adduct', 'num_peaks', 'inchikey14', 'molecular_formula'])
print('instrument_type values:')
print(pf['instrument_type'].value_counts(dropna=False).head(30).to_string())
print()
print('lib x instrument (top 20):')
print(pf.groupby(['ingest_lib', 'instrument_type'], observed=True).size().sort_values(ascending=False).head(20).to_string())
print()
print('unique structures per lib:')
print(pf.groupby('ingest_lib', observed=True)['inchikey14'].nunique().sort_values(ascending=False).to_string())
print()
print('formula multiplicity (structures per formula) overall:')
vc = pf.drop_duplicates('inchikey14')['molecular_formula'].value_counts()
print('n formulas', len(vc), 'p50/p90/p99/max structures-per-formula', vc.quantile([.5,.9,.99]).to_dict(), vc.max())
print()
t = pd.read_parquet(TEST)
print('TEST rows', len(t), 'cols', list(t.columns))
print(t.head(2).to_string()[:1200])
print()
p = pd.read_parquet(PANEL)
print('PANEL rows', len(p), 'cols', list(p.columns))
print(p.dtypes.to_string())
print(p.head(2).to_string()[:2000])
