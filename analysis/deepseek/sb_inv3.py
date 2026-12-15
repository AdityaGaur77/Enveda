"""Inventory the v66 SIM shards / budget parquet: what columns could carry a fusion arm."""
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
for rel in ('analysis/deepseek/work/budget/sim_buckets.parquet',
            'analysis/deepseek/work/budget/sim_ranks.parquet',
            'analysis/deepseek/work/budget/sim_truth.parquet',
            'analysis/deepseek/work/budget/sim_buckets_class.parquet'):
    p = ROOT / rel
    if not p.exists():
        print('MISSING', rel)
        continue
    f = pq.ParquetFile(str(p))
    print(rel, 'rows', f.metadata.num_rows)
    print('  cols', f.schema_arrow.names)
print()
for d in sorted((ROOT / 'work').glob('out_v66-sim*')):
    fs = sorted(d.rglob('*'))
    print(d.name, len([x for x in fs if x.is_file()]))
    for x in fs[:12]:
        print('   ', x.relative_to(ROOT), x.stat().st_size)
