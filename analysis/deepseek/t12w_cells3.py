import json, re
from pathlib import Path
nb = json.loads(next(Path('kaggle/p531r2w').glob('*.ipynb')).read_text(encoding='utf8'))
pats = [r'0\.48', r'lam', r'\bfused\b', r'zscore', r'_z\(', r'fuse', r'weight']
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    hits = []
    for p in pats:
        n = len(re.findall(p, s))
        if n:
            hits.append(f'{p}:{n}')
    if hits:
        print(i, len(s), ' '.join(hits))
print('--- any cell defining the list order from scores? ---')
for i in (7, 34, 37):
    s = ''.join(nb['cells'][i]['source'])
    for m in re.finditer(r'.{60}(0\.48|0\.22|lam_|_LAM).{60}', s):
        print(i, repr(m.group(0)))
