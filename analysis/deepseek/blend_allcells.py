import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path('kaggle/p514-kz/casmi26-p514-kz.ipynb').read_text(encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    s = ''.join(c.get('source', ''))
    head = next((l for l in s.splitlines() if l.strip()), '')[:78]
    print(f'all{i:02d} {c["cell_type"][:4]} {len(s):7d} | {head}')
