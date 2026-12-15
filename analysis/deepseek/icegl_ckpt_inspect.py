"""Read the ICEBERG / GLACIER checkpoints' own metadata without unpickling them.

A torch .pt is a zip whose `*/data.pkl` member holds the pickled objects; pickled strings are plain ASCII
with a length prefix, so scanning the raw bytes for keywords is enough to recover the hyper-parameters and
any dataset names, and it never executes pickle code.

Prints, per checkpoint: sha256, size, member list, and every keyword hit with +/- 90 bytes of context.

  py -3.14 -X utf8 analysis/deepseek/icegl_ckpt_inspect.py
"""
import hashlib
import os
import re
import zipfile

ROOT = r'C:\Users\adity\Downloads\Enveda'
CKPTS = [
    os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-iceberg', 'ckpt', 'gen.pt'),
    os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-iceberg', 'ckpt', 'inten.pt'),
    os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-glacier', 'ckpt', 'glacier.pt'),
]
KEYS = [b'nist', b'NIST', b'massspecgym', b'MassSpecGym', b'msg', b'canopus', b'gnps', b'nplib',
        b'NPLIB', b'dset', b'dataset', b'spectra_dset', b'magma', b'hparam', b'train', b'val',
        b'ckpt_path', b'data_name', b'split']


def show(path):
    print('=' * 100)
    print(os.path.relpath(path, ROOT), os.path.getsize(path), 'bytes')
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    print('sha256', h.hexdigest())
    with zipfile.ZipFile(path) as z:
        print('members', z.namelist()[:12], '... total', len(z.namelist()))
        names = [n for n in z.namelist() if n.endswith('data.pkl')]
        for n in names:
            blob = z.read(n)
            print(f'--- {n} ({len(blob)} bytes)')
            hits = 0
            for k in KEYS:
                start = 0
                while True:
                    i = blob.find(k, start)
                    if i < 0:
                        break
                    a, b = max(0, i - 90), min(len(blob), i + 90)
                    seg = blob[a:b]
                    txt = ''.join(chr(c) if 32 <= c < 127 else '.' for c in seg)
                    print(f'  [{k.decode()}] @{i}: {txt}')
                    start = i + 1
                    hits += 1
                    if hits > 60:
                        print('  ... truncated')
                        return
            if not hits:
                print('  no keyword hit')


for p in CKPTS:
    if os.path.exists(p):
        show(p)
    else:
        print('MISSING', p)
