"""Collect every fusion/forward-model timing line found in local logs (CPU-risk job)."""
import json
import re
from pathlib import Path

ROOTS = [Path('work'), Path('kaggle'), Path('analysis')]
KEYS = ('ICE+GL', 'icegl2', 'reranked=', '[ice ', '[gl ', 'ICE meta', 'GL meta',
        'pred_per_s', 'run_ice', 'run_gl', 'ICE_BUDGET', 'GL_BUDGET')
PAT = re.compile('|'.join(re.escape(k) for k in KEYS))

rows = []
seen = set()
for root in ROOTS:
    if not root.is_dir():
        continue
    for p in root.rglob('*.log'):
        try:
            txt = p.read_text(encoding='utf-8', errors='replace')
        except Exception:
            continue
        if not ('ICE+GL' in txt or 'icegl2' in txt or 'pred_per_s' in txt):
            continue
        hits = [ln.strip() for ln in txt.splitlines() if PAT.search(ln) and len(ln) < 1200]
        if not hits:
            continue
        key = (str(p), len(hits))
        if key in seen:
            continue
        seen.add(key)
        rows.append(f'===== {p}  ({len(hits)} hits)')
        rows.extend('  ' + h for h in hits[:20])

Path('analysis/deepseek/work/cpu_logs.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print(f'{len(rows)} lines, {len(seen)} files -> analysis/deepseek/work/cpu_logs.txt')
