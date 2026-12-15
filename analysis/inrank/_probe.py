"""Scratch probe: schema of the competition train file + NP panel. Not part of the deliverable."""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
PANEL = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark', 'panel.parquet')

pf = pd.read_parquet(TRAIN)
print('train rows', len(pf))
print('columns', list(pf.columns))
print(pf.dtypes.to_string())
print()
print('libraries:')
print(pf['ingest_lib'].value_counts().to_string())
print()
for c in ('precursor_mz', 'num_peaks', 'adduct', 'molecule_id', 'spectrum_id'):
    if c in pf.columns:
        print(c, '->', pf[c].head(3).tolist())
print()
print('ms2 cols sample:')
for c in pf.columns:
    if 'ms2' in c or 'spec' in c or 'peak' in c or 'ce' in c or 'ion' in c:
        v = pf[c].iloc[0]
        s = repr(v)
        print(' ', c, type(v).__name__, s[:160])
