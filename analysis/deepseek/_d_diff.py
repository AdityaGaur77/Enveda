import json, pathlib, difflib
def cells(d):
    ip = sorted((pathlib.Path('kaggle')/d).glob('*.ipynb'))[0]
    nb = json.loads(ip.read_text(encoding='utf-8', errors='replace'))
    return [''.join(c.get('source', [])) for c in nb['cells']]
base = cells('p524')
for d in ['p524sp', 'p524st', 'p524sn']:
    cs = cells(d)
    print('=====', d, 'cells', len(cs))
    # align by source hash where possible
    bset = {}
    for i, s in enumerate(base):
        bset.setdefault(s, []).append(i)
    for j, s in enumerate(cs):
        if s in bset:
            continue
        # find best match by first line
        fl = s.strip().splitlines()[0][:60] if s.strip() else ''
        match = [i for i, bs in enumerate(base) if bs.strip().splitlines() and bs.strip().splitlines()[0][:60] == fl]
        print(f'-- cell {j} NEW/CHANGED first={fl!r} len={len(s)} basematch={match}')
        if match:
            diff = list(difflib.unified_diff(base[match[0]].splitlines(), s.splitlines(), lineterm='', n=1))
            for line in diff[:40]:
                print('   ', line[:180])
