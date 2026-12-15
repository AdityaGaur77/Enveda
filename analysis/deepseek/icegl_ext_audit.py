"""Enumerate provenance/licence text under ext/ and report which assets name a training corpus.

Walks ext/, keeps text files that look like provenance (LICENSE, NOTICE, README, MANIFEST, model card,
config, hparams, dataset-metadata) and prints every line naming NIST20 / NIST / MassSpecGym / NPLIB1 /
CANOPUS / GNPS / MassBank / MoNA / LOTUS, plus every *.pt / *.pkl / *.safetensors / *.bin asset it finds.

Writes analysis/deepseek/work/icegl_ext_audit.txt.
"""
import io
import os
import re

ROOT = r'C:\Users\adity\Downloads\Enveda'
EXT = os.path.join(ROOT, 'ext')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'icegl_ext_audit.txt')

NAME = re.compile(r'(licen[cs]e|notice|readme|manifest|dataset-metadata|config|hparam|model.card|model_card|\.json$|\.txt$|\.md$)', re.I)
ASSET = re.compile(r'\.(pt|pth|ckpt|pkl|safetensors|bin|onnx|npz)$', re.I)
KEY = re.compile(r'(?i)(nist|massspecgym|\bmsg\b|nplib|canopus|gnps|massbank|mona\b|lotus|npatlas|pubchem)')
SKIP_DIR = re.compile(r'(__pycache__|\.git)$')

lines = []
assets = []


def emit(s=''):
    lines.append(s)


for dirpath, dirnames, filenames in os.walk(EXT):
    dirnames[:] = [d for d in dirnames if not SKIP_DIR.search(d)]
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, ROOT)
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        if ASSET.search(fn):
            assets.append((rel, size))
            continue
        if not NAME.search(fn) or size > 3_000_000:
            continue
        try:
            with io.open(p, 'r', encoding='utf-8', errors='replace') as fh:
                text = fh.read()
        except Exception:
            continue
        hits = [(i, ln) for i, ln in enumerate(text.split('\n'), 1) if KEY.search(ln)]
        if hits:
            emit('=' * 100)
            emit(f'{rel}  ({size} bytes)')
            for i, ln in hits[:40]:
                emit(f'  L{i}: {ln.strip()[:300]}')

emit('')
emit('=' * 100)
emit('BINARY MODEL ASSETS UNDER ext/')
for rel, size in sorted(assets):
    emit(f'  {size:>12,}  {rel}')

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines) + '\n')
print(f'wrote {OUT}: {len(lines)} lines, {len(assets)} assets')
