"""Is a 10 ppm mass slice of the 55.9M PubChem table cheap enough to use at rerun? Time it."""
import io, os, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
md = pq.ParquetFile(P).metadata
print('rows', md.num_rows, 'row groups', md.num_row_groups, 'cols', md.num_columns)
for i in range(min(3, md.num_row_groups)):
    rg = md.row_group(i)
    print('  rg', i, 'rows', rg.num_rows, 'bytes', round(rg.total_byte_size / 1e6, 1))
names = [md.schema.column(i).name for i in range(md.num_columns)]
mi = names.index('mass')
print('  rg0 mass stats:', md.row_group(0).column(mi).statistics)

for lo, hi in ((347.99, 348.01), (250.0, 1159.0)):
    t0 = time.time()
    d = pq.read_table(P, columns=['ik14', 'smiles', 'formula', 'mass', 'n_syn', 'in_np'],
                      filters=[('mass', '>=', lo), ('mass', '<=', hi)]).to_pandas()
    print(f'filter {lo}-{hi}: {len(d)} rows in {time.time() - t0:.1f}s')
    if len(d) < 5000:
        print('  sample:', d.head(3).to_dict('records'))
