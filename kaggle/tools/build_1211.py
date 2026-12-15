"""12-11 probes on p531r2b (cell 41, plain): r2d = arm b 3-of-4 neural on non-weak, cap 30;
r2x = r2d + weak lists with strict 4-of-4, cap 15. Run from repo root."""
import json, os, shutil

K = 'kaggle/'
CHK = "            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):\n"
CHK_NEW = ("            globals().setdefault('_C2_NV', {})[(mid, c)] = sum(x > y for x, y in zip(rc, rl)) if all(_c2m.isfinite(x) for x in rc) else 0  # p531r2d: votes\n"
           "            if not all(_c2m.isfinite(x) for x in rc) or sum(x > y for x, y in zip(rc, rl)) < (3 if arm == 'b' else 4):  # p531r2d: arm b 3 of 4\n")
SEL = "x['mid'] not in sets[C2_ARM]][:15]  # p531r2b: add non-weak ICE-covered rank-2 swaps, cap 15"
SEL_D = "x['mid'] not in sets[C2_ARM]][:30]  # p531r2d: non-weak rank-2 swaps, 3 of 4 neural, cap 30"
SEL_X = ("x['mid'] not in sets[C2_ARM]][:30] + [x for x in fires['b'] if x.get('weak') is True and x['mid'] not in sets[C2_ARM]"
         " and _C2_NV.get((x['mid'], x['chal']), 0) == 4][:15]  # p531r2x: non-weak 3 of 4 cap 30 + weak 4 of 4 cap 15")


def build(slug, edits, base='p531r2b'):
    shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
    src = [f for f in os.listdir(K + slug) if f.endswith('.ipynb')][0]
    p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(f'{K}{slug}/{src}', p)
    nb = json.load(open(p, encoding='utf8')); s = ''.join(nb['cells'][41]['source'])
    for o, n in edits:
        assert s.count(o) == 1, (slug, o[:70]); s = s.replace(o, n)
    compile(s, slug, 'exec')
    nb['cells'][41]['source'] = s.splitlines(keepends=True)
    json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
    md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
    json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
    sz = os.path.getsize(p); assert sz < 1_000_000, sz
    print(slug, sz, 'ok')


build('p531r2d', [(CHK, CHK_NEW), (SEL, SEL_D)])
build('p531r2x', [(CHK, CHK_NEW), (SEL, SEL_X)])


def insert(slug, base, cells, extra_ds=(), compact=False):
    """Copy base, append code cells at the end (after cell 41 swap + cell 42 proof check), merge datasets."""
    shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
    src = [f for f in os.listdir(K + slug) if f.endswith('.ipynb')][0]
    p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(f'{K}{slug}/{src}', p)
    nb = json.load(open(p, encoding='utf8'))
    for code in cells:
        compile(code, slug, 'exec')
        nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True)))
    if compact:
        for c in nb['cells']:
            if c['cell_type'] == 'markdown':
                c['source'] = []
        json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))
    else:
        json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
    md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
    md['dataset_sources'] = list(md.get('dataset_sources', [])) + [d for d in extra_ds if d not in md.get('dataset_sources', [])]
    json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
    sz = os.path.getsize(p); assert sz < 1_000_000, sz
    print(slug, sz, 'ok')


SIB = open('research/r1211/sib_cell.py', encoding='utf8').read()
insert('p531sib', 'p531r2b', [SIB])
_c = json.load(open('research/r1211/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction.ipynb', encoding='utf8'))
NEON = ''.join([x for x in _c['cells'] if x['cell_type'] == 'code'][39]['source'])
assert NEON.startswith('# Bridge _C2_E160_STATE'), NEON[:60]
import zlib, base64
NEON_PACKED = ("import zlib as _nz, base64 as _nb\n_NEON_Z = '" + base64.b64encode(zlib.compress(NEON.encode('utf-8'), 9)).decode()
               + "'\nexec(compile(_nz.decompress(_nb.b64decode(_NEON_Z)).decode('utf-8'), 'neon17_cell', 'exec'), globals())\n")
assert zlib.decompress(base64.b64decode(NEON_PACKED.split("'")[1])).decode('utf-8') == NEON
insert('p531r2c', 'p531r2b', [NEON_PACKED], extra_ds=['cosmorin/casmi26-neon-3neural-scorers'], compact=True)
insert('p531net', 'p531r2b', [open('research/r1211/net_cell.py', encoding='utf8').read()])
# stack of the two new ideas: SIB first, then NETSWAP (net skips lists whose rank 1 already changed vs submission_pre_c2probe.csv)
insert('p531sn', 'p531r2b', [SIB, open('research/r1211/net_cell.py', encoding='utf8').read()])


def insert_at(slug, base, idx, code, extra_ds=()):
    """Copy base, insert one code cell at index idx (ISV goes after cell 41 swap, before cell 42 proof)."""
    shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
    src = [f for f in os.listdir(K + slug) if f.endswith('.ipynb')][0]
    p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(f'{K}{slug}/{src}', p)
    nb = json.load(open(p, encoding='utf8')); compile(code, slug, 'exec')
    nb['cells'].insert(idx, dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True)))
    json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
    md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
    md['dataset_sources'] = list(md.get('dataset_sources', [])) + [d for d in extra_ds if d not in md.get('dataset_sources', [])]
    json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
    sz = os.path.getsize(p); assert sz < 1_000_000, sz
    print(slug, sz, 'ok')


insert_at('p531isv', 'p531r2b', 42, open('research/r1213/isdb_cell.py', encoding='utf8').read(), extra_ds=['ditygr/casmi26-isdb-lotus-pack'])
# p531max = everything priced positive: r2x (cell 41) + ISV (index 42) + SIB then NETSWAP appended last
insert_at('p531max', 'p531r2x', 42, open('research/r1213/isdb_cell.py', encoding='utf8').read(), extra_ds=['ditygr/casmi26-isdb-lotus-pack'])
_p = 'kaggle/p531max/casmi26-p531max.ipynb'; _nb = json.load(open(_p, encoding='utf8'))
for _code in (SIB, open('research/r1211/net_cell.py', encoding='utf8').read()):
    compile(_code, 'p531max', 'exec')
    _nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=_code.splitlines(keepends=True)))
json.dump(_nb, open(_p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
assert os.path.getsize(_p) < 1_000_000, os.path.getsize(_p); print('p531max', os.path.getsize(_p), 'ok')
