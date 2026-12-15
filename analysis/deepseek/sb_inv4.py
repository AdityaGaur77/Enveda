"""Schema + sample of one SIM shard's rank_rows / eng1_rows."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
D = ROOT / 'work' / 'out_v66-sim0'
for name in ('rank_rows.parquet', 'eng1_rows.parquet'):
    p = D / name
    df = pd.read_parquet(p)
    print('=' * 100)
    print(name, df.shape)
    print(list(df.columns))
    print(df.head(3).to_string()[:3000])
m = json.loads((D / 'run_manifest.json').read_text())
print('=' * 100)
print('manifest', json.dumps(m, indent=1)[:1500])
for f in ('sim_ranks.csv', 'sim_truth.csv'):
    print('=' * 100)
    print(f)
    print((D / f).read_text(encoding='utf-8')[:600])
