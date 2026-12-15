import json, re
from pathlib import Path
nb = json.loads(next(Path('kaggle/p531r2w').glob('*.ipynb')).read_text(encoding='utf8'))
print(''.join(nb['cells'][42]['source']))
print('==== cell 0 key lines')
for ln in ''.join(nb['cells'][0]['source']).split('\n'):
    if re.search(r'rank 1|rank-1|top-1|accuracy|metric|scor', ln, re.I):
        print(' ', ln.strip()[:170])
print('==== cell 1 key lines')
for ln in ''.join(nb['cells'][1]['source']).split('\n'):
    if re.search(r'rank 1|rank-1|top-1|accuracy|metric|scor', ln, re.I):
        print(' ', ln.strip()[:170])
