import json
import glob

for path in sorted(glob.glob('work/r1bench/scores_*.json')):
    print('===', path)
    try:
        with open(path, encoding='utf-8') as f:
            obj = json.load(f)
    except Exception as e:
        print('ERR', e)
        continue
    if isinstance(obj, dict):
        keys = list(obj.keys())[:5]
        print('dict keys sample', keys)
        for k in keys[:1]:
            v = obj[k]
            print('value type', type(v))
            print(str(v)[:800])
    elif isinstance(obj, list):
        print('list len', len(obj))
        print(str(obj[0])[:800])
    break
