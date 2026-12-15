"""Whole-notebook wall times for the paired GPU/CPU commit kernels in kout/."""
import re
from pathlib import Path

KOUT = Path(r'C:\Users\adity\AppData\Local\Temp\opencode\kout')
rows = []
for d in sorted(KOUT.iterdir()):
    if not d.is_dir():
        continue
    for p in d.glob('casmi26-*.log'):
        txt = p.read_text(encoding='utf-8', errors='replace')
        ts = [float(m.group(1)) for m in re.finditer(r'"time":([0-9.]+)', txt)]
        if not ts:
            continue
        rows.append((max(ts), d.name, p.name, len(ts)))

rows.sort()
print(f'{"last_t":>9} {"h":>5}  dir / log')
for t, d, n, c in rows:
    print(f'{t:9.1f} {t/3600:5.2f}  {d:14} {n}  ({c} ts)')
