import json, re
from pathlib import Path
nb = json.loads(next(Path('kaggle/p531r2w').glob('*.ipynb')).read_text(encoding='utf8'))
for i in (2, 4, 7, 11, 13, 17, 33, 34, 35, 38):
    s = ''.join(nb['cells'][i]['source'])
    print(f'===== cell {i} ({len(s)} chars)')
    for n, ln in enumerate(s.split('\n'), 1):
        if re.search(r'\blam\b|0\.48|weight|fuse', ln):
            print(f'  {n}: {ln.strip()[:150]}')
