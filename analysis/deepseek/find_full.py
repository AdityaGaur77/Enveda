"""Locate full scoring-rerun evidence: p5tail 400-molecule walls, pipeline receipts, ICE/GL in full runs."""
import json
import re
from pathlib import Path

roots = [Path('work'), Path('kaggle'), Path('analysis')]
files = []
for r in roots:
    if r.is_dir():
        files += list(r.rglob('*.log')) + list(r.rglob('*.json')) + list(r.rglob('*.txt'))

pat_rerun = re.compile(r'"is_rerun":\s*true')
pat_p5 = re.compile(r'"molecules":\s*400')
pat_ice = re.compile(r'ICE\+GL finished|skipped: session guard|ICE\+GL rerank')
rows = []
for p in files:
    if p.stat().st_size > 40_000_000:
        continue
    try:
        txt = p.read_text(encoding='utf-8', errors='replace')
    except Exception:
        continue
    hit_r = bool(pat_rerun.search(txt))
    hit_p5 = bool(pat_p5.search(txt))
    hit_i = bool(pat_ice.search(txt))
    if not (hit_r or hit_i):
        continue
    rows.append((str(p), hit_r, hit_p5, hit_i, len(txt)))

print(f'{len(rows)} files with is_rerun:true or ICE+GL lines\n')
for p, r, p5, i, n in rows[:80]:
    print(f'rerun={int(r)} m400={int(p5)} icegl={int(i)} {n:9d}B  {p}')

print('\n=== p5tail full-400 records (molecules 400) anywhere')
for p in files:
    if p.suffix != '.log' or p.stat().st_size > 20_000_000:
        continue
    try:
        txt = p.read_text(encoding='utf-8', errors='replace')
    except Exception:
        continue
    for m in re.finditer(r'\[p5tail\].{0,600}', txt):
        seg = m.group(0)
        if '"molecules": 400' in seg or '"is_rerun": true' in seg:
            print(f'{p}\n    {seg[:420]}')

print('\n=== ICE+GL lines in any log')
for p in files:
    if p.suffix != '.log' or p.stat().st_size > 20_000_000:
        continue
    try:
        txt = p.read_text(encoding='utf-8', errors='replace')
    except Exception:
        continue
    for ln in txt.splitlines():
        if pat_ice.search(ln):
            print(f'{p}: {ln[:260]}')
