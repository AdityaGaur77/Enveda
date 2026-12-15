"""Make a CPU (no-GPU) twin of a pushed kernel dir: python make_cpu_kernel.py <dir> ..."""
import json, os, shutil, sys
from pathlib import Path

BASE = Path(r'C:\Users\adity\Downloads\Enveda\kaggle')
for name in sys.argv[1:]:
    src = BASE / name
    meta = json.load(open(src / 'kernel-metadata.json', encoding='utf8'))
    dst = BASE / (name + '-cpu')
    dst.mkdir(exist_ok=True)
    nbname = [f for f in os.listdir(src) if f.endswith('.ipynb')][0]
    nb = json.load(open(src / nbname, encoding='utf8'))
    # the frozen pipeline asserts a GPU via nvidia-smi; a stand-in on PATH lets CPU runs proceed
    _cpu = [
        "import os, stat, shutil",
        "if shutil.which('nvidia-smi') is None:",
        "    os.makedirs('/kaggle/working/cpubin', exist_ok=True)",
        "    _f = '/kaggle/working/cpubin/nvidia-smi'",
        "    open(_f, 'w').write(chr(10).join(['#!/bin/sh', 'echo CPU-only', '']))",
        "    os.chmod(_f, os.stat(_f).st_mode | stat.S_IEXEC)",
        "    os.environ['PATH'] = '/kaggle/working/cpubin:' + os.environ['PATH']",
        "    print('[cpu] nvidia-smi stand-in on PATH', flush=True)"]
    nb['cells'].insert(0, {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': [l + chr(10) for l in _cpu]})
    compile(''.join(nb['cells'][0]['source']), 'cpu_cell', 'exec')
    json.dump(nb, open(dst / nbname, 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))  # compact: Kaggle's ~1 MB notebook limit
    meta['id'] = meta['id'] + '-cpu'
    meta['title'] = meta['title'] + ' cpu'
    meta['enable_gpu'] = False
    meta.pop('machine_shape', None)
    meta['is_private'] = True
    json.dump(meta, open(dst / 'kernel-metadata.json', 'w', encoding='utf8'), indent=2, ensure_ascii=False)
    print('built', dst, '| id', meta['id'], '| gpu', meta['enable_gpu'], '| nb', os.path.getsize(dst / nbname))
