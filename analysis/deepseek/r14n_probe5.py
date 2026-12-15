import json
from pathlib import Path
W = Path(__file__).resolve().parents[2]/'analysis/deepseek/work'
for j in ['an_np/prepare.json','an_np/results.json']:
    d=json.load(open(W/j))
    print('==',j)
    for k,v in d.items():
        print(' ',k,'=',str(v)[:200])
    print()
b=json.load(open(W/'an_np/bench.json'))
print('bench rows sample:', json.dumps(b['rows'][0], default=str)[:800] if isinstance(b['rows'],list) else str(b['rows'])[:800])
print('n rows', len(b['rows']) if hasattr(b['rows'],'__len__') else '')
