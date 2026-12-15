"""CPU notebook (kaggle/p514-vt2-cpu): every 'cuda' occurrence with context, plus RUN_PIPELINE."""
import json
import re
from pathlib import Path

nb = json.loads(Path('kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb').read_text(encoding='utf-8'))
cells = [''.join(c.get('source', [])) for c in nb['cells']]
out = []
out.append(f'{len(cells)} cells')
for idx, src in enumerate(cells):
    hits = [m.start() for m in re.finditer(r'cuda', src)]
    if not hits:
        continue
    out.append(f'\n===== cell {idx}: {len(hits)} cuda hits, {len(src)} chars')
    shown = 0
    for pos in hits:
        if shown >= 12:
            out.append('  ...')
            break
        seg = src[max(0, pos - 110):pos + 90].replace('\n', ' | ')
        out.append(f'  @{pos}: {seg}')
        shown += 1

# RUN_PIPELINE / RUN_MODE definition
out.append('\n\n===== RUN_PIPELINE / RUN_MODE / score mode')
for idx, src in enumerate(cells):
    for m in re.finditer(r'^.*(RUN_PIPELINE|RUN_MODE|SCORE_?MODE|is_full_run).*$', src, re.M):
        line = m.group(0).strip()
        if len(line) > 200:
            line = line[:200]
        out.append(f'  c{idx:02d}: {line}')

# the embedded neural_scores.py in the CPU notebook
import ast
out.append('\n\n===== embedded neural_scores.py device lines (CPU notebook)')
for idx, src in enumerate(cells):
    if "MODULES['neural_scores.py']" not in src:
        continue
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            t = node.targets[0]
            if isinstance(t.value, ast.Name) and t.value.id == 'MODULES':
                try:
                    key = ast.literal_eval(t.slice)
                    val = ast.literal_eval(node.value)
                except Exception:
                    continue
                if key != 'neural_scores.py':
                    continue
                out.append(f'  cell {idx}: {len(val)} chars')
                for i, ln in enumerate(val.splitlines(), 1):
                    if re.search(r'device|cuda|argv|__main__', ln):
                        out.append(f'    {i:4}: {ln[:200]}')

Path('analysis/deepseek/work/cpu_nb_cuda.txt').write_text('\n'.join(out), encoding='utf-8')
print('wrote work/cpu_nb_cuda.txt', len(out), 'lines')
