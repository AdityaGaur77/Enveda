import glob, json, sys, os

p = sys.argv[1]
if os.path.isdir(p):
    p = [os.path.join(p, f) for f in os.listdir(p) if f.endswith('.ipynb')][0]
nb = json.load(open(p, encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
print(f"## {p}  code cells={len(cells)}")
needles = sys.argv[2:] or ['C2_CAP']
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    if any(n in src for n in needles):
        print(f"=== CELL {i} ===")
        print(src[:8000])
        print()
