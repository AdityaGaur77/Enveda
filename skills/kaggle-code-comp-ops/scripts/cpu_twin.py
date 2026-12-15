"""Make a CPU twin of a GPU kernel dir: <dir>-cpu with enable_gpu false and a GPU stand-in first cell.

usage: python cpu_twin.py <kernel_dir> [...]

Why: CPU sessions have their own concurrency limit (5 vs 2 GPU), so a twin lets a test start now; the owner
can switch it to GPU on the website. The stand-in only acts when nvidia-smi is missing, so the same notebook
still runs on GPU. Every cell index shifts by +1 in the twin - build probes of twins with cell N+1.
Some pipelines cannot finish on CPU (time budgets); check one twin end to end before relying on them.
"""
import json, os, sys

STANDIN = [
    "import os, stat, shutil",
    "if shutil.which('nvidia-smi') is None:",
    "    os.makedirs('/kaggle/working/cpubin', exist_ok=True)",
    "    _f = '/kaggle/working/cpubin/nvidia-smi'",
    "    open(_f, 'w').write(chr(10).join(['#!/bin/sh', 'echo CPU-only', '']))",
    "    os.chmod(_f, os.stat(_f).st_mode | stat.S_IEXEC)",
    "    os.environ['PATH'] = '/kaggle/working/cpubin:' + os.environ['PATH']",
    "    print('[cpu] nvidia-smi stand-in on PATH', flush=True)"]

for src in sys.argv[1:]:
    src = os.path.normpath(src)
    dst = src + '-cpu'
    os.makedirs(dst, exist_ok=True)
    nbname = [f for f in os.listdir(src) if f.endswith('.ipynb')][0]
    nb = json.load(open(os.path.join(src, nbname), encoding='utf8'))
    cell = {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': [l + '\n' for l in STANDIN]}
    compile(''.join(cell['source']), 'standin', 'exec')
    nb['cells'].insert(0, cell)
    # compact JSON keeps the twin under the ~1 MB push limit
    json.dump(nb, open(os.path.join(dst, nbname), 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))
    meta = json.load(open(os.path.join(src, 'kernel-metadata.json'), encoding='utf8'))
    meta.pop('id_no', None)
    meta.update(id=meta['id'] + '-cpu', title=meta['title'] + ' cpu', enable_gpu=False, is_private=True)
    meta.pop('machine_shape', None)
    json.dump(meta, open(os.path.join(dst, 'kernel-metadata.json'), 'w', encoding='utf8'), indent=1)
    size = os.path.getsize(os.path.join(dst, nbname))
    assert size < 1_000_000, f'{dst}: {size} bytes, over the push limit'
    print('built', dst, meta['id'], size)
