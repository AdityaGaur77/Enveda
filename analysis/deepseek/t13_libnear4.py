"""T13 part 4: the warm-regime complement from r13_feats (195 v69/web1208 queries with real
library_max and shipped truth rank): leader-right and truth-present rates by library_max band.
Only the list outcome is used (no neural score is recomputed); it prices the COST regime the rule
would fire in, not the gain."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
W = ROOT / 'analysis/deepseek/work'
f = pd.read_parquet(W / 'r13_feats.parquet')
print(f.shape, f.columns.tolist())
print(f[['qk', 'trank', 'lib', 'bucket', 'mrr']].head(3).to_string())
def band(x):
    return ('<0.6' if x < 0.6 else '0.6-0.7' if x < 0.7 else '0.7-0.825' if x < 0.825
            else '>=0.825')
f['band'] = f.lib.map(band)
g = f.groupby('band').agg(n=('qk', 'size'), rank1=('trank', lambda s: int((s == 1).sum())),
                          present=('trank', lambda s: int((s > 0).sum())),
                          med_trank=('trank', 'median'))
print(g.to_string())
print()
print('overall rank1', int((f.trank == 1).sum()), '/', len(f))
out = dict(n=int(len(f)), bands=g.reset_index().to_dict('records'))
(W / 't13_libnear4.json').write_text(json.dumps(out, indent=1, default=str), encoding='utf8')
