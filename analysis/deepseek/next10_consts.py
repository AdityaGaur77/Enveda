"""List top-of-cell constant assignments for the stage cells of kz."""
import re
from pathlib import Path

D = Path(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\next10')
pat = re.compile(r'^([A-Z][A-Z0-9_]{2,})\s*=\s*(.+)$')
for p in sorted(D.glob('c*.py')):
    if p.name in ('c00.py',):
        continue
    lines = p.read_text(encoding='utf-8').splitlines()
    out = []
    for i, s in enumerate(lines[:120], 1):
        m = pat.match(s.strip())
        if m and 'assert' not in s:
            out.append(f'  L{i}: {s.strip()[:150]}')
    if out:
        print(f'== {p.name}')
        print('\n'.join(out[:25]))
