import hashlib, os

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def head_tail(path, edge=4 << 20):
    size = os.path.getsize(path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(edge))
        f.seek(size - edge)
        h.update(f.read(edge))
    return h.hexdigest()

TEXTS = {
    'glacier LICENSE-NOTICE': ('ext/ahmedberatozer__casmi26-glacier/LICENSE-NOTICE.txt',
                               '563c9951ffb47543beeff63df8006b0ba5ab9785a23acfb5311a6b4ceaf44f55', 1489),
    'glacier MANIFEST':       ('ext/ahmedberatozer__casmi26-glacier/MANIFEST.json',
                               '53bf3f8724cb0d8ddbb104254deda88b0a90502e3ab031aa42cbbf010b38634d', 6286),
    'glacier README':         ('ext/ahmedberatozer__casmi26-glacier/README.md',
                               '430b17c774e84f76204aa83b2672d39d31de9f1479eff8a2a3663bcc8ce000ac', 2423),
    'iceberg LICENSE-NOTICE': ('ext/ahmedberatozer__casmi26-iceberg/LICENSE-NOTICE.txt',
                               '2bdc24cdcfda1c536a17d8af6a85b6028b19369527d84db8cc81800228897bce', 1003),
    'iceberg MANIFEST':       ('ext/ahmedberatozer__casmi26-iceberg/MANIFEST.json',
                               '78ab2dff112b1e9a043a8025bf8b57839be3f4b94f2e87fc61becbef4c804f8b', 6163),
    'iceberg README':         ('ext/ahmedberatozer__casmi26-iceberg/README.md',
                               '1a36864cb19161b84742f9cb8f323f795b5b3e8e1d739474b7b205acd2d8601f', 3879),
}

WEIGHTS = {
    'gen.pt':     ('ext/ahmedberatozer__casmi26-iceberg/ckpt/gen.pt',
                   'deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea', None),
    'inten.pt':   ('ext/ahmedberatozer__casmi26-iceberg/ckpt/inten.pt',
                   'c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068', None),
    'glacier.pt': ('ext/ahmedberatozer__casmi26-glacier/ckpt/glacier.pt',
                   '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12',
                   'ec42d203c09a167fc2d0dc9020679f05de07ec5920ff26eca2da21b737b88788'),
}

out = []
for name, (path, want, wbytes) in TEXTS.items():
    b = open(path, 'rb').read()
    got = hashlib.sha256(b).hexdigest()
    out.append(f'TEXT {name}: {"MATCH v4g" if got == want else "DIFF"}  {len(b):,}B (v4g {wbytes:,}B)  {path}')

for name, (path, want, wht) in WEIGHTS.items():
    size = os.path.getsize(path)
    if wht is None:                     # <=32 MiB upstream -> full sha recorded
        got = sha(path)
        out.append(f'WEIGHT {name}: {"MATCH v4g" if got == want else "DIFF"}  {size:,}B  full {got}')
    else:                               # >32 MiB -> v4g recorded head4M+tail4M only
        got, ht = sha(path), head_tail(path)
        out.append(f'WEIGHT {name}: local full {got} (ext manifest) | head/tail {ht} '
                   f'{"MATCH v4g" if ht == wht else "DIFF vs v4g"}  {size:,}B')

print('\n'.join(out))
open('analysis/deepseek/work/icegl_v4g_cmp.txt', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
