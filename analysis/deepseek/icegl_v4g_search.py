import glob
import io
import os
import re

ROOT = r'C:\Users\adity\Downloads\Enveda'
pat = re.compile(sys_arg := r'attributed-v4g|v4g-reproduction|v4g_reproduction', re.I)
hits = 0
for p in glob.glob(os.path.join(ROOT, 'ref_notebooks/**/*.ipynb'), recursive=True) + \
         glob.glob(os.path.join(ROOT, 'ref_notebooks/**/*.py*'), recursive=True):
    if os.path.getsize(p) > 20_000_000:
        continue
    s = io.open(p, encoding='utf-8', errors='replace').read()
    for m in pat.finditer(s):
        a, b = max(0, m.start() - 300), min(len(s), m.end() + 300)
        print('=' * 80)
        print(os.path.relpath(p, ROOT), f'@{m.start()}')
        print(s[a:b].replace('\\n', '\n')[:700])
        hits += 1
        if hits > 40:
            raise SystemExit
print('hits', hits)
