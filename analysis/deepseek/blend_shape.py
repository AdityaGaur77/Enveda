import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
p = Path(sys.argv[1])
d = json.loads(p.read_text(encoding='utf-8'))
if isinstance(d, dict):
    print('dict keys', len(d))
    k = next(iter(d))
    v = d[k]
    print('first key', k, type(v))
    if isinstance(v, dict):
        print('  subkeys', list(v)[:20])
        for kk in list(v)[:6]:
            vv = v[kk]
            if isinstance(vv, list):
                print(f'   {kk}: list {len(vv)} sample {vv[:2]}')
            elif isinstance(vv, dict):
                print(f'   {kk}: dict keys {list(vv)[:12]}')
            else:
                print(f'   {kk}: {type(vv)} {str(vv)[:100]}')
else:
    print('list', len(d))
    m = d[0]
    print('keys', list(m))
    for k, v in m.items():
        if isinstance(v, list):
            print(f'  {k}: list {len(v)} :: {str(v)[:160]}')
        elif isinstance(v, dict):
            print(f'  {k}: dict keys {list(v)} :: {str(v)[:200]}')
        else:
            print(f'  {k}: {type(v).__name__} {str(v)[:120]}')
