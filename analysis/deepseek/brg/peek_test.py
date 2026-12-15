import pandas as pd, pyarrow.parquet as pq
pd.set_option('display.width', 250)
d = pq.read_table('data/test.parquet').to_pandas()
print(d.shape, list(d.columns))
print(d.head(2).to_string()[:1500])
print()
print('n unique molecule_id', d.molecule_id.nunique() if 'molecule_id' in d else 'NA')
for c in d.columns:
    if d[c].dtype == object and d[c].astype(str).str.len().max() < 60:
        print(c, d[c].value_counts().head(5).to_dict())
