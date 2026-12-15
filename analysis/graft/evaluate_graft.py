"""graft step 4: genrank evaluate.py (unchanged code) + generator-side features for the generated products.

Extra features (NaN for pool rows): n_parents (how many spectral parents produce the product), gscore (log10 library
count of the grafted substituent), p_modcos and prank of the best parent, tani_p (Tanimoto product-parent).
Everything else (folds, scenarios R / P, gates, W_ABS) is analysis/genrank/evaluate.py.

py -3.11 -I -X utf8 analysis/graft/evaluate_graft.py [src tag, default _graft]  -> work/genrank/report<tag>x.json
"""
import shutil
import sys

import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/genrank'
SRC = sys.argv[1] if len(sys.argv) > 1 else '_graft'
TAG = SRC + 'x'
EXTRA = ['n_parents', 'gscore', 'p_modcos', 'prank', 'tani_p']

D = pd.read_parquet(f'{OUT}/cands{SRC}.parquet')
P = pd.read_parquet(f'{OUT}/products{SRC}.parquet')
if 'gscore' in P:
    D = D.merge(P[['mid', 'smiles', 'gscore']].drop_duplicates(['mid', 'smiles']), on=['mid', 'smiles'], how='left')
    D.loc[D.origin == 'pool', 'gscore'] = float('nan')
else:
    D['gscore'] = float('nan')
D.to_parquet(f'{OUT}/cands{TAG}.parquet')
for f in ('products', 'funnel_mol'):
    shutil.copyfile(f'{OUT}/{f}{SRC}.parquet', f'{OUT}/{f}{TAG}.parquet')

sys.argv = [sys.argv[0], TAG]
sys.path.insert(0, f'{ROOT}/analysis/genrank')
import evaluate as E  # noqa: E402

_orig = E.build_lists


def build_lists(D, k):
    T, feats = _orig(D, k)
    return T, feats + [c for c in EXTRA if c in T]


E.build_lists = build_lists
E.main()
