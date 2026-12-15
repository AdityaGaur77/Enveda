"""Dump kaggle/p514-kz cells to analysis/deepseek/work/next10/ and index them."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
nb = json.loads((ROOT / 'kaggle/p514-kz/casmi26-p514-kz.ipynb').read_text(encoding='utf-8'))
out = ROOT / 'analysis/deepseek/work/next10'
out.mkdir(parents=True, exist_ok=True)
idx = []
k = 0
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] != 'code':
        idx.append(f'[{i}] md len={len(src)} first={src.splitlines()[0][:100] if src else ""}')
        continue
    p = out / f'c{k:02d}.py'
    p.write_text(src, encoding='utf-8')
    first = src.strip().splitlines()[0] if src.strip() else ''
    idx.append(f'[{i}] c{k:02d}.py bytes={len(src)} lines={src.count(chr(10))+1} first={first[:110]}')
    k += 1
(out / 'index.txt').write_text('\n'.join(idx), encoding='utf-8')
print(f'{len(nb["cells"])} cells, {k} code cells')
print('\n'.join(idx))
