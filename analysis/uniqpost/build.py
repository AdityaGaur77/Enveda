"""Build kaggle/vt509-nist-uniqpost: vt509-nist + UNIQ re-run as the last cell (kaggle/p500/uniqpost_cell.py).
The UNIQ cell is wrapped as _SRC_UNIQ = r'''...''' + exec (same run, its source kept for the re-run, like make_post.py);
markdown cells are emptied (Kaggle answers a bare 400 above ~1 MB).  usage: py -3.11 -I -X utf8 analysis/uniqpost/build.py"""
import json, os
from pathlib import Path

K = Path(__file__).resolve().parents[2] / 'kaggle'
b, v = 'vt509-nist', 'vt509-nist-uniqpost'
nb = json.load(open(K / b / f'casmi26-{b}.ipynb', encoding='utf8'))
cs = nb['cells']
src = lambda c: ''.join(c['source'])
iu = [i for i, c in enumerate(cs) if c['cell_type'] == 'code' and src(c).lstrip().startswith('_UNIQ_NOTEBOOK = True')]
ivt = [i for i, c in enumerate(cs) if c['cell_type'] == 'code' and 'VT_RULE =' in src(c)]
assert len(iu) == 1 and len(ivt) == 1 and iu[0] < ivt[0], (iu, ivt)
s = src(cs[iu[0]])
assert "'''" not in s and not s.endswith(chr(92))
cs[iu[0]]['source'] = [f"_SRC_UNIQ = r'''{s}'''\nexec(compile(_SRC_UNIQ, '<UNIQ>', 'exec'))\n"]
for c in cs:
    if c['cell_type'] == 'markdown':
        c['source'] = []
cell = (K / 'p500' / 'uniqpost_cell.py').read_text(encoding='utf8')
cs.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': [cell]})
out = K / v; out.mkdir(exist_ok=True)
for f in out.glob('*.ipynb'):
    f.unlink()
p = out / f'casmi26-{v}.ipynb'
json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False)
m = json.load(open(K / b / 'kernel-metadata.json'))
m.pop('id_no', None)
m.update(id=f'ditygr/casmi26-{v}', title='casmi26 vt509-nist uniqpost', code_file=p.name)
json.dump(m, open(out / 'kernel-metadata.json', 'w'), indent=2)
n = os.path.getsize(p)
print('built', p, n, 'bytes')
assert n < 1_000_000, n
