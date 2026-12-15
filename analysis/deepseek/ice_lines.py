"""Exact ICE/GL lines from the one GPU log where both scored real molecules."""
import re
from pathlib import Path

for p in [Path('kaggle/nn480-ctrl/out/submission_pipeline.log')] + sorted(Path('work').glob('**/submission_pipeline.log'))[:6]:
    if not p.is_file():
        continue
    txt = p.read_text(encoding='utf-8', errors='replace')
    hits = [ln for ln in txt.splitlines() if re.search(r'ICE input|ICE meta|GL meta|GLACIER|ICE ', ln)]
    if not hits:
        continue
    print(f'\n===== {p}')
    for ln in hits[:12]:
        print('  ', ln[:400])
