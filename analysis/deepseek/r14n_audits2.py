import json, os
from pathlib import Path
R = Path(__file__).resolve().parents[2]
for f in ['work/runlogs/p531s/frozen_run_info.json','work/runlogs/p531s/candidate_audit.json','work/runlogs/p531s/experiment_audit.json']:
    p=R/f
    try:
        d=json.load(open(p))
        print('==',f, type(d).__name__)
        if isinstance(d,dict):
            for k,v in list(d.items())[:40]:
                print(' ',k,'=',str(v)[:200])
        else:
            print(str(d)[:500])
    except Exception as e: print(f,'ERR',repr(e)[:150])
    print()
