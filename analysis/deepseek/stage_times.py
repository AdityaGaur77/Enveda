"""Extract run_stage '✓ x min <stage> N s' lines and tag lines from GPU and CPU kernel logs."""
import re
from pathlib import Path

cands = [
    Path('work/out_nn480_v1/casmi26-nn480.log'),
    Path('work/out_v5/casmi26-v5.log'),
    Path('work/klogs/p482-smoke/casmi26-p482-smoke.log'),
]
for p in sorted(Path('work').glob('out_*/casmi26-*.log')):
    if p not in cands:
        cands.append(p)

for p in cands:
    if not p.is_file():
        continue
    txt = p.read_text(encoding='utf-8', errors='replace')
    lines = []
    for ln in txt.splitlines():
        m = re.search(r'"data":"(.*)"\}', ln)
        d = m.group(1) if m else ln
        if re.search(r'вњ“|✓|PIPELINE CELL \d+ DONE|Neural scorer|VT OVERLAY|ICE|GLACIER|ICEBERG', d):
            t = re.search(r'"time":([0-9.]+)', ln)
            lines.append(f'  t={float(t.group(1)) if t else -1:8.1f}  {d[:190]}')
    if not lines:
        continue
    print(f'\n===== {p} ({len(lines)} lines)')
    for ln in lines[:60]:
        print(ln)
