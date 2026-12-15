import pyarrow.parquet as pq
from pathlib import Path
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
p = ROOT / 'data/train.parquet'
pf = pq.ParquetFile(p)
print('train rows', pf.metadata.num_rows)
print('train cols', pf.schema_arrow.names)
print()
sp = ROOT / 'analysis/deepseek/work/big_depth_tims_spectra.parquet'
print('tims spectra rows', pd.read_parquet(sp).shape)
print(pd.read_parquet(sp).columns.tolist())
print()
pop = ROOT / 'analysis/deepseek/work/big_depth_population.parquet'
print('pop', pd.read_parquet(pop).shape, pd.read_parquet(pop).columns.tolist())
print()
w = ROOT / 'analysis/deepseek/work/big_depth_windows.parquet'
print('windows', pd.read_parquet(w).shape, pd.read_parquet(w).columns.tolist())
print()
for d in ['ext/ahmedberatozer__casmi26-pubchem-tier', 'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior']:
    print(d)
    for f in sorted((ROOT/d).glob('*')):
        print('  ', f.name, f.stat().st_size)
