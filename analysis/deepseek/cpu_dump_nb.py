import json, os, re

NB = 'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'
outdir = 'analysis/deepseek/work/p514vt2'
os.makedirs(outdir, exist_ok=True)
nb = json.load(open(NB, encoding='utf-8'))
lines = []
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    flat = src.replace('\n', ' ')[:110]
    lines.append(f'[{i:3d}] {c["cell_type"]:8s} {len(src):7d}  {flat}')
    if c['cell_type'] == 'code' and src.strip():
        open(f'{outdir}/c{i:02d}.py', 'w', encoding='utf-8').write(src)
open(f'{outdir}/index.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print(f'{len(nb["cells"])} cells -> {outdir}')
