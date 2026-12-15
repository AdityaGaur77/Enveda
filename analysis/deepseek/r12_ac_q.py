"""Decide what the Enveda-public Acanthaceae table really is, and whether it can help.

Q1: prefix semantics ('e' / 'n' / 'g') - which source dataset?
Q2: are the 'e' structures already in our train set (leak) or only in the candidate pool?
Q3: for the test molecules with an 'e' match at 3 ppm, is that key in our produced 25-list?
"""
import pathlib, json, glob, os, gzip, csv, collections
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet').drop_duplicates('k14').reset_index(drop=True)
props['prefix'] = props.uid.str.split('_').str[0]
print('--- uid structure ---')
for p in sorted(props.prefix.unique()):
    sub = props[props.prefix == p]
    third = collections.Counter(u.split('_')[2] for u in sub.uid)
    print(f'  {p}: n={len(sub)} third-field={dict(list(third.most_common(8)))}')

# --- Q2: train membership
print('\n--- train.parquet ---')
tr = pd.read_parquet(ROOT / 'data' / 'train.parquet')
print('train shape', tr.shape)
print('train cols', list(tr.columns))
for c in tr.columns:
    if 'key' in c.lower() or 'inch' in c.lower() or 'source' in c.lower() or 'lib' in c.lower():
        print('   col', c, 'sample', str(tr[c].iloc[0])[:60], 'nunique', tr[c].nunique())
