"""Find the frozen-pipeline full-run time (400 molecules) and the p482-smoke pipeline log shape."""
import json
import re
from pathlib import Path

print('=== execution_receipt.json anywhere under work/ kaggle/ analysis/')
n = 0
for root in ('work', 'kaggle', 'analysis'):
    for p in Path(root).rglob('execution_receipt.json'):
        try:
            j = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        n += 1
        print(f"  {p}: molecules={j.get('processed_molecules')} full={j.get('is_full_run')} keys={sorted(j)[:8]}")
print('  total', n)

print('\n=== logs containing is_full_run / processed_molecules')
pat = re.compile(r'is_full_run|processed_molecules|Pipeline time')
seen = 0
for root in ('work', 'kaggle', 'analysis'):
    for p in Path(root).rglob('*.log'):
        try:
            txt = p.read_text(encoding='utf-8', errors='replace')
        except Exception:
            continue
        hits = [ln for ln in txt.splitlines() if pat.search(ln)]
        if not hits:
            continue
        seen += 1
        print(f'  {p} ({len(hits)} hits)')
        for ln in hits[:3]:
            print('     ', ln[:240])
print('  total logs', seen)

print('\n=== p482-smoke submission_pipeline.log tail')
p = Path('work/klogs/p482-smoke/submission_pipeline.log')
if p.is_file():
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    for ln in lines[:6]:
        print('  head:', ln[:200])
    for ln in lines[-12:]:
        print('  tail:', ln[:200])
