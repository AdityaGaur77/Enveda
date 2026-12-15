import json, sys, io
p, i = sys.argv[1], int(sys.argv[2])
nb = json.load(open(p, encoding='utf-8'))
c = nb['cells'][i]
src = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else (c.get('source') or '')
out = sys.argv[3] if len(sys.argv) > 3 else None
if out:
    io.open(out, 'w', encoding='utf-8').write(src)
    print('wrote', out, len(src))
else:
    print(src)
