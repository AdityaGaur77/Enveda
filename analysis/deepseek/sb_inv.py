"""Inventory: isobench features columns, bench sizes, neural-score coverage."""
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'work' / 'isobench'
for p in sorted(W.glob('*.parquet')):
    s = pq.ParquetFile(str(p))
    print(p.name, 'rows', s.metadata.num_rows, 'cols', s.schema_arrow.names)
print()
for p in sorted(W.glob('*.json')):
    print(p.name, round(p.stat().st_size / 1024, 1), 'KB')
