"""Scan every embedded module in the frozen notebook for CUDA assumptions."""
import ast
import re
from pathlib import Path

c08 = Path('analysis/deepseek/work/p514vt2/c08.py').read_text(encoding='utf-8')
tree = ast.parse(c08)
mods = {}
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
        t = node.targets[0]
        if isinstance(t.value, ast.Name) and t.value.id == 'MODULES':
            try:
                mods[ast.literal_eval(t.slice)] = ast.literal_eval(node.value)
            except Exception:
                pass

out = []
for name, src in sorted(mods.items()):
    hits = [(i, ln) for i, ln in enumerate(src.splitlines(), 1)
            if re.search(r'cuda|device|gpu|torch', ln, re.I)]
    out.append(f'\n===== {name}  ({len(src)} chars, {len(hits)} device/torch lines)')
    for i, ln in hits[:25]:
        out.append(f'  {i:4}: {ln.strip()[:190]}')

Path('analysis/deepseek/work/modules_cuda.txt').write_text('\n'.join(out), encoding='utf-8')
print('\n'.join(out[:120]))
