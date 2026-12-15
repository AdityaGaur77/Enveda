"""Idea 3 (26-40 rescue) feasibility on p531s -- THE decisive artefact check.

Question: does `frozen_candidate_evidence.parquet` (written by the frozen upstream
pipeline, read by cell_37 for library_max and by cell_33's support rule for
main_rank) contain a candidate list LONGER than 25 per molecule?  If yes, the
"26-40 headroom" that topn.md monetised exists in p531s and can be spliced in
by ONE new cell (no edits to existing cells).  If no, the idea is dead on p531s.
"""
import os
import pandas as pd

P = r'analysis/deepseek/p524_kaggle_out/frozen_candidate_evidence.parquet'
print('exists:', os.path.isfile(P), os.path.getsize(P) if os.path.isfile(P) else '')
df = pd.read_parquet(P)
print('shape:', df.shape)
print('columns:', list(df.columns))
print('dtypes:')
print(df.dtypes.to_string())

mid_col = 'molecule_id'
g = df.groupby(mid_col)
sizes = g.size()
print()
print('rows per molecule: n_mols=%d  min=%d  median=%d  mean=%.1f  max=%d  p90=%d' % (
    len(sizes), sizes.min(), sizes.median(), sizes.mean(), sizes.max(),
    sizes.quantile(0.9)))

for c in ('main_rank', 'engine2_rank', 'pubchem_rank', 'prefusion_rank'):
    if c in df.columns:
        r = g[c].max()
        print('max %-14s per mol: min=%d median=%d max=%d ; overall max=%d' % (
            c, r.min(), r.median(), r.max(), df[c].max()))

print()
print('molecules with >25 rows: %d / %d' % ((sizes > 25).sum(), len(sizes)))
print('molecules with >=40 rows: %d / %d' % ((sizes >= 40).sum(), len(sizes)))

print()
print('=== head of one molecule with many rows ===')
big = sizes.sort_values(ascending=False).index[0]
sub = df[df[mid_col] == big]
cols = [c for c in ('molecule_id', 'metric_key', 'main_rank', 'prefusion_rank', 'engine2_rank',
                    'pubchem_rank', 'library_max', 'smiles', 'formula', 'neutral_mass') if c in df.columns]
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
print(sub[cols].head(45).to_string())
