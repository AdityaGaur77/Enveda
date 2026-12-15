import json
from pathlib import Path
nb = json.loads(next(Path('kaggle/p531r2w').glob('*.ipynb')).read_text(encoding='utf8'))
s = ''.join(nb['cells'][41]['source']).split('\n')
print('\n'.join(f'{i+1:3}: {l}' for i, l in enumerate(s[:95])))
