"""Timeline summary of every kernel log in work/klogs (CPU-risk job)."""
import json
import re
from pathlib import Path

rows = []
for p in sorted(Path('work/klogs').rglob('*.log')):
    txt = p.read_text(encoding='utf-8', errors='replace')
    ts = [float(m.group(1)) for m in re.finditer(r'"time":([0-9.]+)', txt)]
    n_rows = None
    mols = re.findall(r'molecules["\']?[: ]+(\d+)(?:/(\d+))?', txt)
    marks = [ln for ln in txt.splitlines() if re.search(r'molecules \d+/\d+|VT OVERLAY|ICE\+GL|reranked=|\[vt\] session', ln)]
    rows.append((str(p), len(txt.splitlines()), max(ts) if ts else None))
    print(f'===== {p}  lines={len(txt.splitlines())} last_t={max(ts) if ts else None}')
    for ln in marks[:8]:
        d = re.search(r'"data":"(.*)"\}', ln)
        print('   ', (d.group(1) if d else ln)[:230])
