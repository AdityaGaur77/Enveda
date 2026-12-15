import json, os, re, base64, sys, io, difflib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'


def get_blob(path):
    nb = json.load(open(path, encoding='utf-8'))
    for c in nb['cells']:
        if c.get('cell_type') != 'code':
            continue
        s = ''.join(c['source']) if isinstance(c['source'], list) else (c['source'] or '')
        m = re.search(r'FROZEN_B64\s*=\s*', s)
        if m:
            i = m.end()
            while i < len(s) and s[i] in 'rbu':
                i += 1
            if s[i:i + 3] in ("'''", '"""'):
                q = s[i:i + 3]; i += 3
            else:
                q = s[i]; i += 1
            return base64.b64decode(s[i:s.find(q, i)].strip())
    return None


def src(path):
    nb = json.loads(get_blob(os.path.join(R, path)))
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c.get('cell_type') == 'code']


common = src(r'ref_notebooks\top511\ozertuu_casmi26-0-511-from-peaks-to-structures\casmi26-0-511-from-peaks-to-structures.ipynb')
for name, p, idx in [('claw', r'ref_notebooks\gloriachen0816_casmi26-r10-claw-maxzero\casmi26-r10-claw-maxzero.ipynb', 33),
                     ('happy', r'ref_notebooks\heliosli_happy-to-make-the-dataset-public-if-it-helps\happy-to-make-the-dataset-public-if-it-helps.ipynb', 18)]:
    o = src(p)
    print('==', name, 'cell', idx)
    for line in difflib.unified_diff(common[idx].splitlines(), o[idx].splitlines(), 'common', name, lineterm='', n=1):
        print(line)
    print()
