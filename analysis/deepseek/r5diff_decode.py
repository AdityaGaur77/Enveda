import json, sys, os, re, base64, zlib, lzma
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
out = os.path.join(base, 'analysis', 'deepseek', 'r5diff_cells')
os.makedirs(out, exist_ok=True)

def dec(p):
    for f in (base64.b85decode, base64.b64decode):
        for z in (lzma.decompress, zlib.decompress, lambda b: b):
            try:
                t = z(f(p)).decode('utf-8')
                if '\n' in t or t.isprintable(): return t
            except Exception: pass
    return None

def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]

A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
C = load(r'kaggle\p531m\casmi26-p531m.ipynb')

# any base64-ish quoted blob >=200 chars
PAT = re.compile(r"""['"]([A-Za-z0-9+/=!#$%&()*;<>?@^_`{|}~-]{200,})['"]""")
for tag, nb in (('p524',A), ('p531s',B), ('p531m',C)):
    for i,(t,s) in enumerate(nb):
        for j,p in enumerate(PAT.findall(s)):
            d = dec(p)
            if d and len(d)>50:
                fn = os.path.join(out, f'{tag}_cell{i:02d}_payload{j}.txt')
                open(fn,'w',encoding='utf-8').write(d)
print('done')
