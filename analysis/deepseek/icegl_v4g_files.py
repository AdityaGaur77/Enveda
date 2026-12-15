import glob
import io
import os
import re

ROOT = r'C:\Users\adity\Downloads\Enveda'
pats = [re.compile(r'casmi26-glacier__|casmi26-iceberg__|glacier__ckpt|iceberg__ckpt', re.I),
        re.compile(r'flat_transport_names_with_double_underscore_path_separator')]
hits = 0
for p in glob.glob(os.path.join(ROOT, 'ref_notebooks/**/*.ipynb'), recursive=True) + \
         glob.glob(os.path.join(ROOT, '*/*.md')) + glob.glob(os.path.join(ROOT, '*.md')):
    if os.path.getsize(p) > 20_000_000:
        continue
    s = io.open(p, encoding='utf-8', errors='replace').read()
    for pat in pats:
        for m in pat.finditer(s):
            a, b = max(0, m.start() - 400), min(len(s), m.end() + 400)
            print('=' * 80)
            print(os.path.relpath(p, ROOT), f'@{m.start()}')
            print(s[a:b].replace('\\n', '\n')[:900])
            hits += 1
            if hits > 30:
                raise SystemExit
print('hits', hits)
