"""Join one built experiment notebook (kaggle/<name>/*.ipynb) into a single paste-able cell with an environment guard."""
import ast, glob, json, os, sys

ROOT = r'C:\Users\adity\Downloads\Enveda'
name = sys.argv[1] if len(sys.argv) > 1 else 'v53-cons-manual'
nb = json.load(open(glob.glob(os.path.join(ROOT, 'kaggle', name, '*.ipynb'))[0], encoding='utf-8'))
meta = json.load(open(os.path.join(ROOT, 'kaggle', name, 'kernel-metadata.json'), encoding='utf-8'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
# vendor flags are read only when a VEND_W_* knob is non-zero; do not require them otherwise
_cfg_line = next((l for l in code[1].splitlines() if 'knobs:' in l), '') if len(code) > 1 else ''
if 'VEND_W' not in _cfg_line:
    meta['dataset_sources'] = [d for d in meta['dataset_sources'] if d != 'ditygr/casmi26-vendor-flags']

guard = '''# ===== CASMI26 one-cell notebook: %s (account ditygr) =====
# Settings this cell needs (it stops in the first minute if one is wrong):
#   Accelerator GPU T4 x2 | Internet OFF | Python 3.12 environment | these datasets attached:
%s
import sys, glob, subprocess
_need = %r
_missing = [d for d in _need if not glob.glob('/kaggle/input/**/' + d.split('/')[1], recursive=True)]
_gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ')
_problems = []
if sys.version_info[:2] != (3, 12):
    _problems.append(f'Python is {sys.version_info[0]}.{sys.version_info[1]}, need 3.12 (use Copy & Edit of a ditygr casmi26 notebook)')
if _gpus < 1:
    _problems.append('no GPU: set Accelerator to GPU T4 x2')
if _missing:
    _problems.append('datasets not attached: ' + ', '.join(_missing))
if _problems:
    raise SystemExit('SETUP PROBLEM -> fix and run again:\\n  - ' + '\\n  - '.join(_problems))
print('setup check OK: python', sys.version.split()[0], '| GPUs', _gpus, '| datasets', len(_need))
''' % (name, '\n'.join('#     ' + d for d in meta['dataset_sources']), meta['dataset_sources'])

parts = [guard]
for i, c in enumerate(code):
    parts.append(f'\n# ===== part {i + 1} of {len(code)} =====\n' + c + '\n')
cell = ''.join(parts)
ast.parse(cell)
out_dir = os.path.join(ROOT, 'kaggle', 'manual'); os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, f'casmi26-{name}-ONE-CELL.py')
open(out, 'w', encoding='utf-8', newline='\n').write(cell)
one = dict(nb); one['cells'] = [dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=cell)]
json.dump(one, open(out.replace('.py', '.ipynb'), 'w', encoding='utf-8'))
print('wrote', out, f'{len(cell) / 1024:.0f} KB,', cell.count('\n') + 1, 'lines; parts', len(code))
