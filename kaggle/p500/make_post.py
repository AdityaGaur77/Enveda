"""Build <base>-post: NPX and E180X run once before VT (as in the base) and once more after VT, without duplicating
their source (the VT notebooks are near Kaggle's size limit). usage: python make_post.py vt509-nist"""
import json, os, sys
from pathlib import Path

b = sys.argv[1]; here = Path(__file__).parent.parent
nb = json.load(open(here / b / f'casmi26-{b}.ipynb', encoding='utf8'))
cs = nb['cells']
src = lambda c: ''.join(c['source'])
idx = {}
for i, c in enumerate(cs):
    if c['cell_type'] != 'code':
        continue
    s = src(c).lstrip()
    if s.startswith('# ===== ours: NPX'): idx['NPX'] = i
    if s.startswith('# ===== Ours: E180X'): idx['E180X'] = i
    if 'VT_RULE =' in src(c): idx['VT'] = i
assert set(idx) == {'NPX', 'E180X', 'VT'} and idx['VT'] > idx['E180X'], idx
for k in ('NPX', 'E180X'):
    s = src(cs[idx[k]])
    assert "'''" not in s and not s.endswith(chr(92)), k
    cs[idx[k]]['source'] = [f"_SRC_{k} = r'''{s}'''\nexec(compile(_SRC_{k}, '<{k}>', 'exec'))\n"]
post = ("# ditygr: run NPX and E180X again AFTER the VT tier so its inserts get the natural-product priors too\n"
        "print('[post-vt] re-running NPX + E180X', flush=True)\n"
        "for _k in ('NPX', 'E180X'):\n"
        "    try:\n"
        "        exec(compile(globals()['_SRC_' + _k], '<post-' + _k + '>', 'exec'))\n"
        "    except Exception as _e:\n"
        "        print('[post-vt]', _k, 'failed, kept as is:', repr(_e)[:200], flush=True)\n")
cs.insert(idx['VT'] + 1, {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': [post]})
out = here / f'{b}-post'; out.mkdir(exist_ok=True)
for f in out.glob('*.ipynb'):
    f.unlink()
json.dump(nb, open(out / f'casmi26-{b}-post.ipynb', 'w', encoding='utf8'), ensure_ascii=False)
m = json.load(open(here / b / 'kernel-metadata.json'))
m.update(id=f'ditygr/casmi26-{b}-post', title=f'casmi26 {b} post', code_file=f'casmi26-{b}-post.ipynb')
json.dump(m, open(out / 'kernel-metadata.json', 'w'), indent=2)
print('built', out, os.path.getsize(here / b / f'casmi26-{b}.ipynb'), '->', os.path.getsize(out / f'casmi26-{b}-post.ipynb'))
