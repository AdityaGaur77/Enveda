import json, sys, io
p = sys.argv[1]
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
nb = json.load(open(p, encoding='utf-8'))
print('cells', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    kind = c['cell_type']
    print(f'\n=== CELL {i} {kind} len={len(src)}')
    print(src[:lim])
