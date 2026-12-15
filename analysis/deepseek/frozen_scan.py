"""Decode FROZEN_B64 from the CPU notebook and list every CUDA/device touchpoint inside it."""
import ast
import base64
import json
import re
from pathlib import Path

c08 = Path('analysis/deepseek/work/p514vt2/c08.py').read_text(encoding='utf-8')
tree = ast.parse(c08)
b64 = None
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'FROZEN_B64':
        b64 = ast.literal_eval(node.value)
nb = json.loads(base64.b64decode(b64))
cells = [''.join(c.get('source', [])) for c in nb['cells']]
print(f'frozen notebook: {len(cells)} cells, {sum(len(c) for c in cells)/1e6:.3f} MB of source')

out = []
for i, src in enumerate(cells):
    for m in re.finditer(r'[^\n]*(run_ice|run_gl|device=|ICE_BUDGET|GL_BUDGET|cuda|BASE_ICE|CELL19_ICE)[^\n]*', src):
        out.append((i, m.group(0).strip()[:200]))
print(f'\n{len(out)} cuda/device lines inside the frozen pipeline')
seen = set()
for i, ln in out[:80]:
    print(f'  c{i:02d}: {ln}')

# the full cell list, to see whether the frozen pipeline includes ICE/GL cells
print('\nfirst lines of each cell:')
for i, src in enumerate(cells):
    head = src.strip().splitlines()[0][:110] if src.strip() else '(empty)'
    print(f'  c{i:02d} {len(src):6d}  {head}')
