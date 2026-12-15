import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]
p = R / 'work/r1bench/bench_npc.json'
d = json.load(open(p))
print(type(d).__name__, len(d) if hasattr(d, '__len__') else '')
if isinstance(d, dict):
    print('keys', list(d.keys())[:10])
    for k in list(d.keys())[:2]:
        v = d[k]
        print('--', k, type(v).__name__)
        if isinstance(v, dict):
            for kk, vv in list(v.items())[:8]:
                print('   ', kk, type(vv).__name__, str(vv)[:120])
        else:
            print('   ', str(v)[:150])
elif isinstance(d, list):
    print('elem0', type(d[0]).__name__, str(d[0])[:300])
