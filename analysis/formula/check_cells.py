"""The built notebooks must hold the CURRENT cell source, as the last code cell (local dev only)."""
import json
from pathlib import Path

ROOT = Path('C:/Users/adity/Downloads/Enveda')
src = (ROOT / 'kaggle/p500/formula_cell.py').read_text(encoding='utf-8')
for name, mode, dry in (('formula', 'hybrid', False), ('formulap', 'pure', False), ('lookup', 'lookup', False)):
    p = ROOT / f'kaggle/vt509-nist-{name}/casmi26-vt509-nist-{name}.ipynb'
    nb = json.load(open(p, encoding='utf-8'))
    cell = ''.join(nb['cells'][-1]['source'])
    want = src.replace("_FT_MODE = 'hybrid'", f"_FT_MODE = '{mode}'")
    if dry:
        want = want.replace('_FT_COMMIT_DRY = False', '_FT_COMMIT_DRY = True')
    assert cell == want, (name, 'stale cell', len(cell), len(want))
    assert nb['cells'][-1]['cell_type'] == 'code'
    assert sum('_FT_MODE' in ''.join(c['source']) for c in nb['cells']) == 1, 'cell inserted twice'
    print(f'{p.name}: last code cell identical to formula_cell.py (mode={mode}), {p.stat().st_size} bytes, '
          f'{len(nb["cells"])} cells')
