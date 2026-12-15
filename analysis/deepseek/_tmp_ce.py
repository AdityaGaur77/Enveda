import pyarrow.parquet as pq, numpy as np, pandas as pd
pf=pq.ParquetFile(r'C:\Users\adity\Downloads\Enveda\data\train.parquet')
df=pf.read_row_group(0, columns=['collision_energy_ev','collision_energy_orig']).to_pandas()
print(df['collision_energy_ev'].head().tolist())
print(type(df['collision_energy_ev'].iloc[0]))
# check the problematic case
for i,v in enumerate(df['collision_energy_ev'].head(20)):
    print(i, type(v), v)
    break
