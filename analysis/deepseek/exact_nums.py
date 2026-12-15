"""Grab the exact wall-clock numbers the report needs (CPU-risk job)."""
import json
import re
from pathlib import Path

KOUT = Path(r'C:\Users\adity\AppData\Local\Temp\opencode\kout')

print('--- whole-notebook commit wall time, CPU vs GPU (p500 shape)')
for name in ('vcat', 'vcat-cpu', 'vcat3', 'vcat3-cpu'):
    p = next((KOUT / name).glob('casmi26-*.log'), None)
    if not p:
        continue
    ts = [float(m.group(1)) for m in re.finditer(r'"time":([0-9.]+)', p.read_text(encoding='utf-8', errors='replace'))]
    print(f'  {name:10} last_t={max(ts):8.1f}s  ({max(ts)/3600:.2f} h)  lines={len(ts)}')

print('\n--- fusion cell wall, our commit runs (work/out_*)')
for p in sorted(Path('work').glob('out_*/**/*.log')):
    txt = p.read_text(encoding='utf-8', errors='replace')
    hits = [ln for ln in txt.splitlines() if re.search(r'ICE\+GL finished|skipped: session guard|ICE+GL rerank|\] status ok', ln)]
    if not hits:
        continue
    print(f'  {p}')
    for ln in hits[:6]:
        d = re.search(r'"data":"(.*)"\}', ln)
        t = re.search(r'"time":([0-9.]+)', ln)
        print(f'    t={float(t.group(1)) if t else -1:8.1f}  {(d.group(1) if d else ln)[:200]}')

print('\n--- any guard-skip strings anywhere')
pat = re.compile(r'skipped: session guard|ICE NOT RUN|GL NOT RUN|ranker order kept|no multi-isomer groups')
for p in list(Path('work').rglob('*.log')) + list(Path('kaggle').rglob('*.log')):
    txt = p.read_text(encoding='utf-8', errors='replace')
    if pat.search(txt):
        for ln in txt.splitlines():
            if pat.search(ln):
                print(f'  {p}: {ln[:200]}')
