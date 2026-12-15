import json, sys

def peek(path):
    d = json.load(open(path))
    print('==', path)
    print(type(d).__name__)
    if isinstance(d, dict):
        print(list(d)[:15])
        for k in list(d)[:2]:
            v = d[k]
            print(' key', k, type(v).__name__, (list(v)[:10] if isinstance(v, dict) else (len(v) if isinstance(v, list) else v)))
    elif isinstance(d, list):
        print('len', len(d))
        if d:
            print(' first', json.dumps(d[0])[:500])

for p in sys.argv[1:]:
    try:
        peek(p)
    except Exception as e:
        print('ERR', p, e)
