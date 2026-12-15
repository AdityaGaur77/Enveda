"""Inspect ICEBERG / GLACIER checkpoints without unpickling: dump every printable string.

A torch .pt is a zip; the `*/data.pkl` member is a pickle stream of the saved object. Strings in a
pickle are stored with a length prefix as raw bytes, so a printable-run scan recovers the source tag,
the hyper-parameters dict and any dataset name, with no code execution.

Writes analysis/deepseek/work/icegl_ckpt_strings.txt and prints only a summary, because the report is
long and the shell here truncates redirected output.
"""
import hashlib
import io
import os
import re
import zipfile

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'icegl_ckpt_strings.txt')
CKPTS = [
    ('ICEBERG gen', os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-iceberg', 'ckpt', 'gen.pt')),
    ('ICEBERG inten', os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-iceberg', 'ckpt', 'inten.pt')),
    ('GLACIER', os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-glacier', 'ckpt', 'glacier.pt')),
]
RUN = re.compile(rb'[ -~]{5,}')
KEY = re.compile(rb'(?i)(nist|massspecgym|msg|nplib|canopus|gnps|magma|dataset|dset|spectra|train|source|ckpt|split)')

lines = []


def emit(s=''):
    lines.append(s)


for label, path in CKPTS:
    emit('=' * 100)
    emit(f'{label}: {os.path.relpath(path, ROOT)}  {os.path.getsize(path)} bytes')
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    emit(f'sha256 {h.hexdigest()}')
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        emit(f'zip members: {len(names)}')
        for n in names:
            if n.endswith('data.pkl'):
                blob = z.read(n)
                emit(f'--- {n} ({len(blob)} bytes): printable runs >= 5 chars, key hits marked *')
                for m in RUN.finditer(blob):
                    s = m.group().decode('ascii')
                    star = '*' if KEY.search(m.group()) else ' '
                    emit(f'{star} @{m.start():>6}  {s}')
    emit('')

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines) + '\n')
print(f'wrote {OUT} ({len(lines)} lines)')
