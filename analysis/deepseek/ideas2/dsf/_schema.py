import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd, pyarrow.parquet as pq
for p in ['data/test.parquet', 'data/train.parquet']:
    print('==', p)
    try:
        pf = pq.ParquetFile(p)
        print(pf.schema_arrow)
        print('rows', pf.metadata.num_rows)
    except Exception as e:
        print('ERR', e)
