"""Inspect kaggle/p514-vt2-cpu notebook: cell sizes, VT cell, embedded blobs."""
import base64, io, json, os, re, zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
print('cells', len(cells), 'code', sum(c.get('cell_type') == 'code' for c in cells))
for i, c in enumerate(cells):
    src = c.get('source', '')
    if isinstance(src, list):
        src = ''.join(src)
    if c.get('cell_type') != 'code':
        continue
    head = src.lstrip().splitlines()[0][:100] if src.strip() else '<empty>'
    print(i, len(src), repr(head))
