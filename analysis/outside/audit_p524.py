import os, json, base64, zlib, lzma, re

nb = json.load(open('kaggle/p524/casmi26-p524.ipynb', encoding='utf-8'))

def decode_cell(src):
    if '_v66ag_lz.decompress(_v66ag_b64.b85decode(' in src:
        m = re.search(r"b85decode\('([^']+)'\)", src)
        if m:
            return lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')
    if 'zlib.decompress(base64.b64decode(' in src:
        m = re.search(r"base64\.b64decode\(['\"]([A-Za-z0-9+/=]+)['\"]\)", src)
        if m:
            return zlib.decompress(base64.b64decode(m.group(1))).decode('utf-8')
    return src

os.makedirs('analysis/outside/p524_decoded', exist_ok=True)
for idx, c in enumerate(nb['cells']):
    raw = ''.join(c.get('source', []))
    dec = decode_cell(raw)
    ext = 'md' if c.get('cell_type') == 'markdown' else 'py'
    with open(f'analysis/outside/p524_decoded/cell_{idx:02d}.{ext}', 'w', encoding='utf-8') as f:
        f.write(dec)
    if ext == 'py':
        lines = [l for l in dec.splitlines() if l.strip()]
        h1 = lines[0][:90] if lines else ''
        print(f'Cell {idx:02d} ({len(dec):6d}c, {len(lines):4d}L): {h1}')
        if idx == 7:
            m = re.search(r"FROZEN_B64\s*=\s*['\"]([A-Za-z0-9+/=\s]+)['\"]", dec)
            if m:
                fnb = json.loads(base64.b64decode(m.group(1)).decode('utf-8'))
                os.makedirs('analysis/outside/p524_decoded/frozen', exist_ok=True)
                print(f'  -> FROZEN_B64 inner cells: {len(fnb["cells"])}')
                for j, fc in enumerate(fnb['cells']):
                    fraw = ''.join(fc.get('source', []))
                    fext = 'md' if fc.get('cell_type') == 'markdown' else 'py'
                    with open(f'analysis/outside/p524_decoded/frozen/fcell_{j:02d}.{fext}', 'w', encoding='utf-8') as ff:
                        ff.write(fraw)
                    if fext == 'py':
                        fl = [l for l in fraw.splitlines() if l.strip()]
                        fh = fl[0][:85] if fl else ''
                        print(f'     F{j:02d} ({len(fraw):6d}c, {len(fl):3d}L): {fh}')
