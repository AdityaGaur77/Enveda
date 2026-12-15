import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    lines = [l for l in src.splitlines() if l.strip()]
    head = lines[0][:150] if lines else ''
    print(f'c{i:02d} {c["cell_type"][:4]} {len(src):7d} :: {head}')
