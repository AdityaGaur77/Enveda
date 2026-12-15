import json, os, re

root = 'ref_notebooks/1208'
keys = ['board', 'LB', 'score', 'arm', 'measured', 'submission', '0.52', '0.53', '0.54', 'leaderboard']
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d)
    if not os.path.isdir(p):
        continue
    for f in os.listdir(p):
        if not f.endswith('.ipynb'):
            continue
        nb = json.load(open(os.path.join(p, f), encoding='utf-8'))
        cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
        hits = 0
        for i, c in enumerate(cells):
            src = ''.join(c['source'])
            lines = [ln for ln in src.splitlines() if ln.strip().startswith('#') and any(k.lower() in ln.lower() for k in keys)]
            if lines:
                hits += 1
                print(f"--- {d} cell {i}")
                for ln in lines[:40]:
                    print(ln[:220])
        print(f"### {d}: {hits} cells with matching comments, {len(cells)} code cells")
