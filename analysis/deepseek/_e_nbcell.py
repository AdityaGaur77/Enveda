import json, sys
p, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
for i in range(lo, min(hi, len(cells))):
    c = cells[i]
    src = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else (c.get('source') or '')
    print(f'--- cell {i} [{c.get("cell_type")}] {len(src)}')
    if c.get('cell_type') == 'code':
        print(src[:1500])
