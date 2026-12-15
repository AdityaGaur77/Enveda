import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path('kaggle/p514-kz/casmi26-p514-kz.ipynb').read_text(encoding='utf-8'))
pats = ['8.55', '8.65', '8.75', 'run_stage', 'PARALLAX', 'provenance', 'min(960']
for i, c in enumerate(nb['cells']):
    s = ''.join(c.get('source', ''))
    for p in pats:
        for m in re.finditer(re.escape(p), s):
            line = s[:m.start()].count('\n') + 1
            ln = s.splitlines()[line - 1].strip()
            print(f'all{i:02d} L{line} [{p}] {ln[:150]}')
            break
