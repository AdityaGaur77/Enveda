"""Split a notebook into per-cell files, or join per-cell files back into a notebook.

split: python nbcells.py split NOTEBOOK.ipynb OUTDIR   -> OUTDIR/c00.md, c01.py, ...
join:  python nbcells.py join  CELLDIR NOTEBOOK.ipynb  -> notebook with outputs cleared
"""
import json
import os
import sys


def split(nb_path, out_dir):
    nb = json.load(open(nb_path, encoding='utf-8'))
    os.makedirs(out_dir, exist_ok=True)
    for i, c in enumerate(nb['cells']):
        ext = 'md' if c['cell_type'] == 'markdown' else 'py'
        with open(os.path.join(out_dir, f'c{i:02d}.{ext}'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(c['source']))
    meta = {k: v for k, v in nb.items() if k != 'cells'}
    json.dump(meta, open(os.path.join(out_dir, '_nbmeta.json'), 'w', encoding='utf-8'), indent=1)
    print('split', len(nb['cells']), 'cells into', out_dir)


def join(cell_dir, nb_path):
    files = sorted(f for f in os.listdir(cell_dir) if f[0] == 'c' and f.endswith(('.py', '.md')))
    cells = []
    for f in files:
        src = open(os.path.join(cell_dir, f), encoding='utf-8').read()
        lines = src.splitlines(keepends=True)
        if f.endswith('.md'):
            cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': lines})
        else:
            cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines})
    meta_path = os.path.join(cell_dir, '_nbmeta.json')
    meta = json.load(open(meta_path, encoding='utf-8')) if os.path.exists(meta_path) else {
        'metadata': {}, 'nbformat': 4, 'nbformat_minor': 4}
    nb = dict(meta)
    nb['cells'] = cells
    json.dump(nb, open(nb_path, 'w', encoding='utf-8'), indent=1)
    print('joined', len(cells), 'cells into', nb_path)


if __name__ == '__main__':
    cmd, a, b = sys.argv[1:4]
    split(a, b) if cmd == 'split' else join(a, b)
