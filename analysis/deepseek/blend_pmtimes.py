import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
tot = 0.0
rows = []
for i, c in enumerate(nb['cells']):
    pm = (c.get('metadata') or {}).get('papermill') or {}
    d = pm.get('duration')
    src = ''.join(c.get('source', []))
    first = next((l.strip() for l in src.splitlines() if l.strip()), '')
    if d is not None:
        tot += d
    rows.append((i, c.get('cell_type'), d, pm.get('status'), pm.get('end_time'), len(src), first[:110]))
for r in rows:
    i, t, d, st, et, n, first = r
    dd = f'{d:8.2f}' if isinstance(d, (int, float)) else '     -  '
    print(f'f{i:02d} {t[:4]} {dd} {str(st):10s} {str(et)[11:19]:8s} {n:6d} :: {first}')
print(f'TOTAL recorded duration {tot:.1f}s = {tot/60:.1f} min = {tot/3600:.2f} h')
