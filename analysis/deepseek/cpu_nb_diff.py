"""Diff the CPU kernel against the GPU kernel, cell by cell and line by line."""
import difflib
import json

GPU = 'kaggle/p514-vt2/casmi26-p514-vt2.ipynb'
CPU = 'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'


def cells(p):
    nb = json.load(open(p, encoding='utf-8'))
    return [''.join(c.get('source', [])) for c in nb['cells']]


a, b = cells(GPU), cells(CPU)
out = [f'GPU cells {len(a)}  CPU cells {len(b)}']
for i in range(max(len(a), len(b))):
    x = a[i] if i < len(a) else ''
    y = b[i] if i < len(b) else ''
    if x == y:
        out.append(f'[{i:02d}] identical ({len(x)} chars)')
        continue
    out.append(f'[{i:02d}] DIFFERS  gpu={len(x)} cpu={len(y)}')
    for ln in difflib.unified_diff(x.splitlines(), y.splitlines(), 'gpu', 'cpu', lineterm='', n=1):
        if ln.startswith(('---', '+++')):
            continue
        out.append('   ' + ln[:400])

open('analysis/deepseek/work/cpu_nb_diff.txt', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out)[:3000].encode('ascii', 'replace').decode('ascii'))
