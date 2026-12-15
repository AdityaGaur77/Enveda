"""Find every local copy of an ICEBERG/GLACIER checkpoint and every provenance file that names one."""
import hashlib
import io
import os
import re

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'icegl_copies.txt')
NAME = re.compile(r'(glacier|iceberg|gen\.pt$|inten\.pt$|best\.ckpt$|GLACIER_checkpoint)', re.I)
SKIP = re.compile(r'(\.git$|__pycache__$|node_modules$|graphify-out$|\.kilo$)')
EXTRA = re.compile(r'(LICENSE|NOTICE|MANIFEST|dataset-metadata|README)', re.I)

lines = []


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if not SKIP.search(d)]
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, ROOT)
        if NAME.search(fn) and os.path.getsize(p) > 1_000_000:
            lines.append(f'ASSET {os.path.getsize(p):>12,}  {sha(p)}  {rel}')
        elif NAME.search(rel) and EXTRA.search(fn) and os.path.getsize(p) < 2_000_000:
            try:
                t = io.open(p, encoding='utf-8', errors='replace').read()
            except Exception:
                continue
            if re.search(r'(glacier|iceberg)', t, re.I):
                lines.append(f'TEXT  {rel}')

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
