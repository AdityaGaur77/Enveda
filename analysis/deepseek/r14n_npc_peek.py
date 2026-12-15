import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]
p = R / 'analysis/deepseek/r5bench/scores_jnliang4_bench_npc.json'
d = json.load(open(p))
print(type(d).__name__)
if isinstance(d, dict):
    print('keys', list(d.keys())[:20])
    for k in list(d.keys())[:3]:
        v = d[k]
        print(k, type(v).__name__, (list(v.keys())[:10] if isinstance(v, dict) else str(v)[:200]))
else:
    print('len', len(d))
    print(str(d[0])[:400])
