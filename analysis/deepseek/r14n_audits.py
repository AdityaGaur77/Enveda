import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]
for f in ['work/runlogs/p531s/e180x_audit.json','work/runlogs/p531co2/e180x_audit.json',
          'work/runlogs/p531nl/e180x_audit.json','work/runlogs/p524ice/e180x_audit.json',
          'analysis/deepseek/p524_kaggle_out/e180x_audit.json','analysis/deepseek/p524_kaggle_out/npx_audit.json']:
    p=R/f
    try:
        d=json.load(open(p))
        print('==',f)
        for k,v in d.items():
            if k in ('flagged_a','flagged_b','top5_a','top5_b'): continue
            print(' ',k,'=',v)
    except Exception as e: print(f,'ERR',repr(e)[:120])
    print()
