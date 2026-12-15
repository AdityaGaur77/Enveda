import json, os, sys

p = sys.argv[1]
if os.path.isdir(p):
    p = [os.path.join(p, f) for f in os.listdir(p) if f.endswith('.ipynb')][0]
out = sys.argv[2]
idx = int(sys.argv[3]) if len(sys.argv) > 3 else None
nb = json.load(open(p, encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
with open(out, 'w', encoding='utf-8') as f:
    for i, c in enumerate(cells):
        if idx is None or i == idx:
            f.write(f"=== CELL {i} ===\n")
            f.write(''.join(c['source']))
            f.write('\n\n')
print('wrote', out, 'cells', len(cells))
