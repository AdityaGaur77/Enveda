"""Build a probe notebook: py -3.11 -I -X utf8 analysis/probes/build.py <pool|vt|graft>
kaggle/vt509-nist -> kaggle/vt509-nist-probe<name>: probe cell appended LAST, markdown emptied (Kaggle 1 MB limit)."""
import json, sys
from pathlib import Path

name = sys.argv[1]; assert name in ('pool', 'vt', 'graft'), name
K = Path(__file__).resolve().parents[2] / 'kaggle'; P5 = K / 'p500'; base = K / 'vt509-nist'
code = (P5 / 'probe_common.py').read_text(encoding='utf-8')
if name == 'graft':   # graft_cell.py patched: definitions only, union parents, rule never fires, products kept
    g = (P5 / 'graft_cell.py').read_text(encoding='utf-8')
    for old, new in [('_GR_ON = True', '_GR_ON = False'), ('_GR_SIM = False', '_GR_SIM = True'),
                     ('_GR_R1 = (4, 4.0)\n_GR_R2 = (3, 4.0)', '_GR_R1 = (10 ** 9, 1e9)\n_GR_R2 = (10 ** 9, 1e9)'),
                     ("PR = pd.DataFrame(PR); audit['scored']", "PR = pd.DataFrame(PR); _GR['PR'] = PR; audit['scored']")]:
        assert g.count(old) == 1, old; g = g.replace(old, new)
    compile(g, 'graft_cell', 'exec')
    import base64, zlib   # compressed: the plain source puts the notebook over 1 MB
    code += ("\n\n# kaggle/p500/graft_cell.py, patched by analysis/probes/build.py (zlib + base64)\nimport base64 as _b64, zlib as _zl\n"
             f"exec(compile(_zl.decompress(_b64.b64decode('{base64.b64encode(zlib.compress(g.encode('utf-8'), 9)).decode('ascii')}')).decode('utf-8'), 'graft_cell', 'exec'), globals())")
code += '\n\n' + (P5 / f'probe_{name}_cell.py').read_text(encoding='utf-8')
compile(code, f'probe_{name}', 'exec')
nb = json.load(open(base / 'casmi26-vt509-nist.ipynb', encoding='utf8'))
for c in nb['cells']:
    if c['cell_type'] == 'markdown':
        c['source'] = ''
nb['cells'].append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code))
out = K / f'vt509-nist-probe{name}'; out.mkdir(exist_ok=True); f = out / f'casmi26-vt509-nist-probe{name}.ipynb'
txt = json.dumps(nb, ensure_ascii=False)
size = len(txt.encode('utf-8')); assert size < 1_000_000, f'notebook {size} bytes >= 1,000,000 (Kaggle rejects it)'
f.write_text(txt, encoding='utf-8')
m = json.load(open(base / 'kernel-metadata.json')); m.pop('id_no', None)
if name == 'graft' and 'ditygr/casmi26-graft' not in m['dataset_sources']:
    m['dataset_sources'].append('ditygr/casmi26-graft')
m.update(id=f'ditygr/casmi26-vt509-nist-probe{name}', title=f'casmi26 vt509 nist probe{name}', code_file=f.name)
json.dump(m, open(out / 'kernel-metadata.json', 'w'), indent=2)
print('built', f, size, 'bytes')
