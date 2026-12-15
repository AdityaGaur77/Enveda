"""Print the run-mode switches in the CPU notebook's config cell."""
import json
from pathlib import Path

nb = json.loads(Path('kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb').read_text(encoding='utf-8'))
src = ''.join(nb['cells'][3].get('source', []))
for i, ln in enumerate(src.splitlines(), 1):
    print(f'{i:3}: {ln}')
