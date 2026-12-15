"""Dump every cell of a notebook to <out>/cell_XX.{py,md}; also lzma+b85/b64 payloads to cell_XX_dec*.py."""
import json, re, base64, lzma, sys, os, zlib
nb_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
nb = json.load(open(nb_path, encoding='utf-8'))
def dec(p):
    for f in (base64.b85decode, base64.b64decode):
        for z in (lzma.decompress, zlib.decompress, lambda b: b):
            try:
                t = z(f(p)).decode('utf-8')
                if t.isprintable() or '\n' in t: return t
            except Exception: pass
    return None
n = 0
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source']); ext = 'py' if c['cell_type'] == 'code' else 'md'
    open(f'{out}/cell_{i:02d}.{ext}', 'w', encoding='utf-8').write(s)
    for j, p in enumerate(re.findall(r"""['"]([A-Za-z0-9+/=!#$%&()*;<>?@^_`{|}~-]{400,})['"]""", s)):
        t = dec(p)
        if t:
            open(f'{out}/cell_{i:02d}_dec{j}.py', 'w', encoding='utf-8').write(t); n += 1
print(len(nb['cells']), 'cells,', n, 'payloads decoded ->', out)
