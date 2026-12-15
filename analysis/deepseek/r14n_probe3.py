import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
W = ROOT/'analysis/deepseek/work'
for j in ['an_np/prepare.json','an_np/results.json','an_np/calibration.json']:
    d=json.load(open(W/j))
    print('==',j)
    for k,v in d.items():
        s=str(v)
        print(' ',k,':',s[:300])
    print()
