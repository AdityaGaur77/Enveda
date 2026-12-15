# SUPERSEDED: this compares bench InChIKey14s against test.parquet molecule_ids, which are different
# id spaces, so the '0/11 present' line is meaningless. The valid polarity check is t13_neg_compose.py
# (27/400 all-negative in the real test file).
import pandas as pd
from pathlib import Path
import sys
R = Path(r'C:/Users/adity/Downloads/Enveda')
t = pd.read_parquet(R / 'data/test.parquet', columns=['molecule_id', 'ionization_mode'])
print('rows', len(t), 'molecules', t.molecule_id.nunique())
print(t.ionization_mode.astype(str).str.lower().str.strip().value_counts().to_string())
po = t.assign(p=t.ionization_mode.astype(str).str.strip().str.lower().str.startswith('pos')).groupby(t.molecule_id.astype(str)).p.all()
neg = sorted(po.index[~po])
print('neg-only molecules in test.parquet:', len(neg))
sys.path.insert(0, str(R / 'analysis/deepseek'))
import t13_neg_price as tp          # noqa: E402  (prints its own region run)
mine = set(tp.NEG)
print('of the 11 bench neg-only keys, present in test.parquet:', len(mine & set(neg)))
print('missing from test.parquet:', sorted(mine - set(neg)))
print('bench key -> modes:', {k: sorted(set(t[t.molecule_id.astype(str) == k].ionization_mode.astype(str))) for k in sorted(mine)})
