import json, os, re, base64, hashlib, sys, io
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
            q = s[i]
            if s[i:i + 3] in ("'''", '"""'):
                q = s[i:i + 3]
                i += 3
            else:
                i += 1
            j = s.find(q, i)
            blob = s[i:j].strip()
            return base64.b64decode(blob)
    return None


files = {
    'common': r'ref_notebooks\top511\ozertuu_casmi26-0-511-from-peaks-to-structures\casmi26-0-511-from-peaks-to-structures.ipynb',
    'claw': r'ref_notebooks\gloriachen0816_casmi26-r10-claw-maxzero\casmi26-r10-claw-maxzero.ipynb',
    'happy': r'ref_notebooks\heliosli_happy-to-make-the-dataset-public-if-it-helps\happy-to-make-the-dataset-public-if-it-helps.ipynb',
}
blobs = {}
for k, p in files.items():
    b = get_blob(os.path.join(R, p))
    blobs[k] = b
    nb = json.loads(b)
    srcs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c.get('cell_type') == 'code']
    blobs[k + '_src'] = srcs
    print(k, 'bytes', len(b), 'cells', len(nb['cells']), 'code', len(srcs), 'sha', hashlib.sha1(b).hexdigest()[:12])

cs = blobs['common_src']
for k in ('claw', 'happy'):
    src = blobs[k + '_src']
    print('\n== diff common ->', k, 'code cells', len(cs), '->', len(src))
    same = sum(1 for a, b in zip(cs, src) if a == b)
    print('identical code cells at the same index:', same)
    for i in range(max(len(cs), len(src))):
        a = cs[i] if i < len(cs) else None
        b = src[i] if i < len(src) else None
        if a != b:
            print('--- cell', i)
            if a is not None:
                print('  common head:', a.strip().splitlines()[:3])
            if b is not None:
                print('  other  head:', b.strip().splitlines()[:3])
            if i > 20:
                break
