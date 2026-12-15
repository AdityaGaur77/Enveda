"""Sanity check of the two built variant notebooks (local dev only)."""
import glob, json, os, sys
from pathlib import Path

for d in ['vt509-nist-graftu', 'vt509-nist-negmode', 'vt509-nist-formula', 'vt509-nist-formulap', 'vt509-nist-lookup']:
    for p in sorted(glob.glob(f'C:/Users/adity/Downloads/Enveda/kaggle/{d}/*.ipynb')):
        nb = json.load(open(p, encoding='utf8'))
        code = [c for c in nb['cells'] if c['cell_type'] == 'code']
        last = ''.join(code[-1]['source'])
        md = sum(len(''.join(c['source'])) for c in nb['cells'] if c['cell_type'] == 'markdown')
        print(f'{os.path.basename(p):45s} {os.path.getsize(p):9d} B  cells={len(nb["cells"])} code={len(code)} '
              f'markdown_chars={md}  last_cell={last.splitlines()[0][:60]!r}')
        if 'formula' in d or 'lookup' in d:
            assert "import os, sys, json, time, glob, uuid, io, csv" in last, 'formula cell is not last'
            assert os.path.getsize(p) < 1024 * 1024
            mode = 'pure' if d.endswith('formulap') else ('lookup' if d.endswith('lookup') else 'hybrid')
            assert last.count("_FT_MODE = '") == 1 and f"_FT_MODE = '{mode}'" in last, (d, mode)
            assert '_FT_COMMIT_DRY = False' in last, (d, 'commit must apply')
            print('   mode ok:', mode, '| _FT_ON = True present:', '_FT_ON = True' in last)
