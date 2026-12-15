"""Peek at the p531s frozen candidate evidence + run info (400 hidden lists surface?)."""
import json
from pathlib import Path

import pandas as pd

p = Path('work/runlogs/p531s/frozen_candidate_evidence.parquet')
d = pd.read_parquet(p)
print('shape', d.shape)
print('columns', d.columns.tolist())
print(d.head(5).to_string())
info = json.load(open('work/runlogs/p531s/frozen_run_info.json'))
print(json.dumps(info, indent=1)[:1500])
