import pandas as pd
from pathlib import Path
R = Path(r'C:/Users/adity/Downloads/Enveda')
t = pd.read_parquet(R / 'data/test.parquet')
t['m'] = t.molecule_id.astype(str)
t['pos'] = t.ionization_mode.astype(str).str.strip().str.lower().str.startswith('pos')
g = t.groupby('m').agg(n=('pos', 'size'), npos=('pos', 'sum'), adds=('adduct', lambda s: sorted(set(s))))
g['kind'] = g.apply(lambda r: 'allneg' if r.npos == 0 else ('allpos' if r.npos == r.n else 'mixed'), axis=1)
print(g.kind.value_counts().to_string())
print('\nallneg: spectra per molecule')
print(g[g.kind == 'allneg'].n.value_counts().sort_index().to_string())
print('\nallneg adducts (top 10)')
from collections import Counter
c = Counter(a for row in g[g.kind == 'allneg'].adds for a in row)
for a, k in c.most_common(10):
    print(' ', a, k)
print('\nmixed molecules:', int((g.kind == 'mixed').sum()))
print('row-level negative share: %.3f' % (1 - t.pos.mean()))
print('\nsample_submission rows:', len(pd.read_csv(R / 'data/sample_submission.csv')))
