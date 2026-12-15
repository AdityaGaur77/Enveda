"""Decode the embedded neural_scores.py from cell 8 and show its device/argv wiring."""
import ast
import re
from pathlib import Path

c08 = Path('analysis/deepseek/work/p514vt2/c08.py').read_text(encoding='utf-8')
tree = ast.parse(c08)
mods = {}
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        t = node.targets[0]
        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == 'MODULES':
            key = ast.literal_eval(t.slice)
            try:
                mods[key] = ast.literal_eval(node.value)
            except Exception:
                pass
print('MODULES keys:', sorted(mods))
src = mods['neural_scores.py']
print('neural_scores.py length:', len(src))
print()
for i, ln in enumerate(src.splitlines(), 1):
    if re.search(r'device|cuda|argv|__main__|^def |score\(', ln):
        print(f'{i:4}: {ln[:220]}')
