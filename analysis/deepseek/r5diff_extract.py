import json, sys, os, base64, zlib, lzma, re, hashlib
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
out = os.path.join(base, 'analysis', 'deepseek', 'r5diff_cells')
os.makedirs(out, exist_ok=True)
def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]
A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
C = load(r'kaggle\p531m\casmi26-p531m.ipynb')
def w(name, s):
    open(os.path.join(out,name), 'w', encoding='utf-8').write(s)
    print('wrote', name, len(s))

def payloads(s):
    res=[]
    for m in re.finditer(r"['\"]([A-Za-z0-9+/=!#$%&()*;<>?@^_`{|}~-]{400,})['\"]", s):
        p=m.group(1)
        for f in (base64.b85decode, base64.b64decode):
            for z in (lzma.decompress, zlib.decompress, lambda b: b):
                try:
                    t=z(f(p)).decode('utf-8')
                    if t.isprintable() or '\n' in t:
                        res.append((m.start(), t)); break
                except Exception: pass
            if res and res[-1][0]==m.start(): break
    return res

for tag, src, idx in [('e160_s', B[37][1], 37), ('e160_m', C[54][1], 54), ('swap_s', B[41][1], 41), ('swap_m', C[59][1], 59), ('fin_s', B[42][1], 42), ('fin_m', C[61][1], 61), ('c32_s', B[32][1], 32), ('c33_s', B[33][1], 33)]:
    for k,(pos,t) in enumerate(payloads(src)):
        w(f'{tag}_payload{k}.txt', t)
