import glob, os, json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = r'C:\Users\adity\Downloads\Enveda\ref_notebooks'
nbs = sorted(glob.glob(os.path.join(root, '**', '*.ipynb'), recursive=True))
print('notebooks', len(nbs))
for p in nbs:
    try:
        nb = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        print('ERR', p, e); continue
    cells = nb.get('cells', [])
    nout = sum(len(c.get('outputs', []) or []) for c in cells if c.get('cell_type') == 'code')
    nimg = 0
    for c in cells:
        for o in (c.get('outputs') or []):
            if 'data' in o and 'image/png' in o['data']:
                nimg += 1
    print('%-90s cells=%3d outputs=%4d imgs=%3d' % (os.path.relpath(p, root)[:90], len(cells), nout, nimg))
