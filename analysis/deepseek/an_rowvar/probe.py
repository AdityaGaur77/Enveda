"""Probe: v69-fair rank_rows columns + dump_npc.pkl structure (row counts, shapes)."""
import collections
import pickle

import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
for k in range(3):
    d = pd.read_parquet(f'{ROOT}/work/out_v69-fair{k}/rank_rows.parquet')
    print(k, d.shape, list(d.columns))

d = pickle.load(open(f'{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl', 'rb'))
print('dump keys:', list(d.keys()), '| T=%.4g fpw=%g bits=%d' % (d['temperature'], d['fpw'], d['fp_bits']))
nr = collections.Counter(len(m['rows']) for m in d['mols'].values())
print('rows per mol:', dict(sorted(nr.items())))
m0 = next(iter(d['mols'].values()))
print('mol keys:', list(m0.keys()), '| cos_raw', m0['cos_raw'].shape, 'P', m0['P'].shape, 'F', m0['F'].shape)
print('row meta sample:', m0['rows'][0])
# adduct mix across rows within a molecule: how often do rows differ in adduct?
mixed = 0
tot = 0
for m in d['mols'].values():
    adds = {r['adduct'] for r in m['rows']}
    tot += 1
    if len(adds) > 1:
        mixed += 1
print('molecules with >1 adduct across rows: %d / %d' % (mixed, tot))
