"""Timeline of the p500 vcat run on GPU vs CPU (CPU-risk job)."""
import json
from pathlib import Path

KOUT = Path(r'C:\Users\adity\AppData\Local\Temp\opencode\kout')

for name in ('vcat', 'vcat-cpu'):
    p = KOUT / name / 'casmi26-vt509-nist-vcat.log'
    if not p.exists():
        cands = list((KOUT / name).glob('*.log'))
        p = cands[0] if cands else None
    if p is None or not p.exists():
        print(f'--- {name}: no log')
        continue
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'===== {name}  {p.name}  {len(lines)} lines')
    for ln in lines:
        try:
            j = json.loads(ln.lstrip(','))
        except Exception:
            continue
        t = j.get('time')
        d = str(j.get('data', '')).replace('\n', ' ')
        print(f'  {t:9.1f}  {d[:190]}')
    print()
