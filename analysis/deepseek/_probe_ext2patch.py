# Probe a511-nist-ext2 for the exact Stage 7 texts needed by patch1130 (audits1130 Changes 1 & 3).
import json, sys, io
sys.stdout.reconfigure(encoding='utf-8')
NB = r'kaggle/a511-nist-ext2/casmi26-a511-nist-ext2.ipynb'
nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']

def joined(c):
    src = c.get('source', '')
    return ''.join(src) if isinstance(src, list) else src

code_idx = [i for i, c in enumerate(cells) if c.get('cell_type') == 'code']
texts = {i: joined(cells[i]) for i in code_idx}

markers = ['_apex_extlib_overlay', 'def _to_k14', 'RemoveStereochemistry',
           'ok = (m > 0)', 'mask = (mz_p > 0)', 'mask = (m > 0)',
           'it >= 0.01', 'it_p >= 0.01', 'MolToInchiKey(_taut_enum.Canonicalize(mol))[:14]',
           'mz2_flat[st:en]', 'row.mzs', 'mz_all[idx]']
print('total cells:', len(cells), 'code cells:', len(code_idx))
for m in markers:
    where = [i for i, t in texts.items() if m in t]
    counts = {i: texts[i].count(m) for i in where}
    print(f'{m!r}: cells={where} counts={counts}')

# dump the overlay cell(s) in full
for i, t in texts.items():
    if '_apex_extlib_overlay' in t:
        out = rf'analysis/deepseek/work/ext2_stage7_cell{i}.py'
        with io.open(out, 'w', encoding='utf-8', newline='') as f:
            f.write(t)
        print('wrote', out, 'lines=', t.count('\n') + (0 if t.endswith('\n') else 1), 'chars=', len(t))
