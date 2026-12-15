import json, re, sys
p = sys.argv[1]
nb = json.load(open(p, encoding='utf-8'))
cells = nb.get('cells', [])
print('cells', len(cells))
for i, c in enumerate(cells[:6]):
    src = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else c.get('source', '')
    print(f'--- cell {i} [{c.get("cell_type")}] {len(src)} chars')
    print(src[:3000])
pat = sys.argv[2] if len(sys.argv) > 2 else None
if pat:
    rx = re.compile(pat, re.I)
    for i, c in enumerate(cells):
        src = ''.join(c.get('source', [])) if isinstance(c.get('source'), list) else c.get('source', '')
        for ln in src.splitlines():
            if rx.search(ln):
                print(f'[{i}] {ln[:200]}')
