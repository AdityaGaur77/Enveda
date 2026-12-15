"""Find short, literal assignment lines anywhere in the kz cells (candidate one-line knobs)."""
import re
from pathlib import Path

D = Path(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\next10')
pat = re.compile(r'^\s{0,8}([A-Za-z_][A-Za-z_0-9]*)\s*=\s*(.{0,90})$')
for p in sorted(D.glob('c*.py')):
    lines = p.read_text(encoding='utf-8').splitlines()
    hits = []
    for i, s in enumerate(lines, 1):
        m = pat.match(s)
        if not m:
            continue
        name, val = m.group(1), m.group(2)
        if len(s) > 120 or 'lambda' in s or val.startswith(('{', '[', '(')) and len(val) > 60:
            continue
        hits.append(f'  L{i}: {s.strip()}')
    if hits:
        print(f'== {p.name} ({len(lines)} lines)')
        print('\n'.join(hits[:30]))
