"""Scan CASMI-26 notebooks for every ICEBERG / GLACIER checkpoint load site.

For each target notebook (JSON, one line per file) this prints, per code cell, every source line that
names a checkpoint file, a model package, a Kaggle dataset input or a torch.load / torch.hub call, plus
the `casmi` metadata block of the notebook.

Also scans analysis/deepseek/frozen_decoded.py (a notebook's cells re-serialised to a single line) and
any .py.txt copies.

Writes analysis/deepseek/work/icegl_loadsites.txt.
"""
import glob
import io
import json
import os
import re
import traceback

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'icegl_loadsites.txt')

TARGETS = []
for pat in [
    'ref_notebooks/p514/**/*.ipynb',
    'ref_notebooks/p514/**/*.py',
    'ref_notebooks/p514/**/*.txt',
    'kaggle/p514-*/*.ipynb',
    'kaggle/a511-nist/*.ipynb',
    'kaggle/a511-nist-*/*.ipynb',
    'kaggle/base_v29/*.ipynb',
    'analysis/deepseek/frozen_decoded.py',
]:
    TARGETS += glob.glob(os.path.join(ROOT, pat), recursive=True)
TARGETS = sorted(set(TARGETS))

PAT = re.compile(
    r'(iceberg|glacier|gl_fuse|gl_runner|ice_runner|ice_ft|ice_shim|ice_rerank|run_ice'
    r'|gen\.pt|inten\.pt|glacier\.pt|best\.ckpt|\.ckpt|torch\.hub|torch\.load'
    r'|/kaggle/input/[\w./-]+|datasets/[\w./-]+'
    r'|nist|NIST|massspecgym|MassSpecGym|nplib|NPLIB|canopus|CANOPUS|gnps|GNPS)',
    re.IGNORECASE)

lines = []


def emit(s=''):
    lines.append(s)


def scan_text(path, text):
    try:
        nb = json.loads(text)
    except Exception:
        emit(f'--- {os.path.relpath(path, ROOT)} (not JSON; raw line scan)')
        for i, ln in enumerate(text.split('\n'), 1):
            if PAT.search(ln):
                emit(f'  L{i}: {ln[:400]}')
        emit('')
        return
    emit('=' * 100)
    emit(f'NOTEBOOK {os.path.relpath(path, ROOT)}  size={len(text)} bytes')
    meta = nb.get('metadata', {})
    cas = meta.get('casmi')
    if cas:
        emit('metadata.casmi = ' + json.dumps(cas, sort_keys=True)[:2000])
    for ci, cell in enumerate(nb.get('cells', [])):
        src = cell.get('source', [])
        if isinstance(src, str):
            src = [src]
        hits = [(li, ln) for li, ln in enumerate(src, 1) if PAT.search(ln)]
        if hits:
            emit(f'--- cell {ci} ({cell.get("cell_type")})  {len(hits)} hit lines')
            for li, ln in hits:
                emit(f'  [{ci}:{li}] {ln.rstrip()[:400]}')
    emit('')


for path in TARGETS:
    try:
        with io.open(path, 'r', encoding='utf-8', errors='replace') as fh:
            scan_text(path, fh.read())
    except Exception:
        emit(f'!!! {path}')
        emit(traceback.format_exc())

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines) + '\n')
print(f'wrote {OUT}: {len(lines)} lines, {len(TARGETS)} targets')
