import sys, json, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
for p in ['work/cooccur/lift.json', 'work/cooccur/report.json', 'work/series/report.json', 'work/genrank/report.json', 'work/specbridge/report.json']:
    print('==', p, os.path.getsize(p) if os.path.exists(p) else 'missing')
    if os.path.exists(p):
        try:
            print(json.dumps(json.load(open(p)), indent=1)[:1200])
        except Exception as e:
            print('ERR', e)
import pandas as pd
d = pd.read_parquet('work/organism/lotus_structure_genus.parquet')
print(d.shape, d.columns.tolist())
print(d.head(8).to_string())
