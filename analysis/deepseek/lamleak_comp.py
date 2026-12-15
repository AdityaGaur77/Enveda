"""Composition sanity check: library source and candidate counts for the MSG subsets."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))

feat = pd.read_parquet(ROOT / 'work/isobench/features.parquet')
print('features.parquet columns:', list(feat.columns))
print('feature rows', len(feat), 'mids', feat.mid.nunique())

S = {
    'ALL': mols,
    'CLEAN': [m for m in mols if not m['truth_in_msg']],
    'NOT_TRAIN': [m for m in mols if not m['truth_in_msg_train']],
    'TRAIN': [m for m in mols if m['truth_in_msg_train']],
}
for name, rows in S.items():
    src = Counter(str(m['mid']).split(':')[0] for m in rows)
    n = len(rows)
    med = sorted(len(m['smis']) for m in rows)[n // 2]
    print(f'\n{name:10s} n={n:5d}  median cands {med}')
    for k, v in src.most_common():
        print(f'   {k:22s} {v:5d}  ({100*v/n:4.1f}%)')
