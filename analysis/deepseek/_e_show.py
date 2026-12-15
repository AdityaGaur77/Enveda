import json, sys
for path in sys.argv[1:]:
    d = json.load(open(path, encoding='utf-8'))
    print('==', path)
    def walk(o, pre=''):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict, list)) and len(str(v)) > 160:
                    print(f'{pre}{k}: <{type(v).__name__} len {len(v)}>')
                    if isinstance(v, dict):
                        walk(v, pre + '  ')
                    elif v and isinstance(v[0], dict):
                        walk(v[0], pre + '  [0].')
                else:
                    s = json.dumps(v)[:150]
                    print(f'{pre}{k}: {s}')
    walk(d)
