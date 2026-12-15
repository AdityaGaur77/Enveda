"""Decode and scan every embedded frozen source in the CASMI-26 notebooks for ICEBERG/GLACIER load sites.

Handles: notebook JSON -> cell source -> long base64 string -> zlib/gzip -> possibly another notebook JSON,
recursively. Reports each matching line with a short window around the match (never a whole JSON line).

Writes analysis/deepseek/work/icegl_embedded.txt.
"""
import base64
import glob
import gzip
import io
import json
import os
import re
import zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'icegl_embedded.txt')

TARGETS = sorted(set(
    glob.glob(os.path.join(ROOT, 'ref_notebooks/p514/**/*.ipynb'), recursive=True)
    + glob.glob(os.path.join(ROOT, 'kaggle/p514-*/*.ipynb'))
    + glob.glob(os.path.join(ROOT, 'kaggle/a511-nist/*.ipynb'))
))

PAT = re.compile(
    r'(iceberg|glacier|ice_runner|gl_runner|ice_fuse|gl_fuse|run_ice|run_gl'
    r'|gen\.pt|inten\.pt|glacier\.pt|torch\.load|\.ckpt|/kaggle/input/[^\s\'"\)]+)',
    re.I)
LONG = re.compile(r'[A-Za-z0-9+/=\r\n]{1500,}')
B64CHARS = re.compile(r'^[A-Za-z0-9+/=\s]+$')

lines = []
seen_blobs = set()


def emit(s=''):
    lines.append(s)


def is_notebook(obj):
    return isinstance(obj, dict) and isinstance(obj.get('cells'), list)


def snippet(line, m):
    a, b = max(0, m.start() - 130), min(len(line), m.end() + 130)
    s = line[a:b].replace('\n', '\\n').strip()
    return ('...' if a else '') + s + ('...' if b < len(line) else '')


def scan_text(label, text, depth=0, indent=''):
    if depth > 6:
        return
    t = text.strip()
    if t.startswith('{'):
        try:
            obj = json.loads(t)
        except Exception:
            obj = None
        if is_notebook(obj):
            cas = obj.get('metadata', {}).get('casmi')
            if cas:
                emit(f'{indent}[{label}] metadata.casmi keys: {sorted(cas)[:20]}')
            for ci, cell in enumerate(obj['cells']):
                src = cell.get('source', [])
                if isinstance(src, str):
                    src = [src]
                scan_text(f'{label}.c{ci}', ''.join(src), depth + 1, indent + '  ')
            return
    for li, ln in enumerate(text.split('\n'), 1):
        m = PAT.search(ln)
        if m:
            emit(f'{indent}[{label}:L{li}] {snippet(ln, m)}')


def scan_blobs(label, text, depth=0, indent=''):
    if depth > 6:
        return
    for m in LONG.finditer(text):
        blob = m.group().strip()
        if len(blob) < 1500 or not B64CHARS.match(blob):
            continue
        try:
            cand = base64.b64decode(blob, validate=False)
        except Exception:
            continue
        layers = ['b64']
        for _ in range(3):
            ok = False
            for name, fn in (('zlib', zlib.decompress), ('gzip', gzip.decompress)):
                try:
                    cand = fn(cand)
                    layers.append(name)
                    ok = True
                    break
                except Exception:
                    pass
            if not ok:
                break
        h = hash(cand)
        if h in seen_blobs:
            continue
        seen_blobs.add(h)
        try:
            dec = cand.decode('utf-8', errors='replace')
        except Exception:
            continue
        tag = '+'.join(layers)
        emit(f'{indent}-- decoded {label} @{m.start()} ({tag}, {len(dec)} chars)')
        scan_text(f'{label}[{tag}]', dec, depth + 1, indent + '  ')


for path in TARGETS:
    text = io.open(path, encoding='utf-8', errors='replace').read()
    nb = json.loads(text)
    emit('=' * 100)
    emit(f'NOTEBOOK {os.path.relpath(path, ROOT)}')
    if nb.get('metadata', {}).get('casmi'):
        emit('metadata.casmi = ' + json.dumps(nb['metadata']['casmi'], sort_keys=True)[:1200])
    for ci, cell in enumerate(nb.get('cells', [])):
        src = cell.get('source', [])
        if isinstance(src, str):
            src = [src]
        s = ''.join(src)
        before = len(lines)
        scan_text(f'c{ci}', s)
        if len(lines) > before:
            scan_blobs(f'c{ci}', s)
    emit('')

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines) + '\n')
print(f'wrote {OUT}: {len(lines)} lines')
