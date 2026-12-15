# Dump the p514-kz notebook's cells to text files for inspection (read-only on the notebook).
import json, sys, io
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
NB = Path(r'C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb')
OUT = Path(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\ce_dump')
OUT.mkdir(parents=True, exist_ok=True)

nb = json.loads(NB.read_text(encoding='utf-8'))
index = []
for i, c in enumerate(nb['cells']):
    src = c.get('source', '')
    if isinstance(src, list):
        src = ''.join(src)
    fn = OUT / f'cell_{i:03d}_{c["cell_type"]}.txt'
    fn.write_text(src, encoding='utf-8')
    index.append(f'{i:3d} {c["cell_type"]:8s} {len(src):7d} B  {src[:90].replace(chr(10), " / ")}')
(OUT / '_index.txt').write_text('\n'.join(index), encoding='utf-8')
print(f'{len(nb["cells"])} cells -> {OUT}')
print('\n'.join(index))
