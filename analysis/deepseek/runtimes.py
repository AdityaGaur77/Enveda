"""Longest observed kernel runs: max stream timestamp per log (CPU-risk job)."""
import json
import re
from pathlib import Path

rows = []
for root in (Path('work'), Path('kaggle'), Path('analysis')):
    if not root.is_dir():
        continue
    for p in root.rglob('*.log'):
        try:
            txt = p.read_text(encoding='utf-8', errors='replace')
        except Exception:
            continue
        if txt.count('stream_name') < 5:
            continue
        best, n, last = 0.0, 0, ''
        for ln in txt.splitlines():
            m = re.search(r'"time":([0-9.]+)', ln)
            if not m:
                continue
            n += 1
            t = float(m.group(1))
            if t > best:
                best = t
                last = ln[:150]
        if n:
            rows.append((best, str(p), n, last))

rows.sort(reverse=True)
print(f'{len(rows)} logs with stream timestamps; top 25 by last timestamp')
for best, p, n, last in rows[:25]:
    print(f'{best/3600:6.2f} h  {best:9.0f}s  n={n:4}  {p}')
    print(f'          last: {last}')
