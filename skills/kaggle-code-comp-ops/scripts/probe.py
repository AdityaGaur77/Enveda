"""Build and verify one-change probes of a Kaggle notebook kernel dir.

usage:
  python probe.py build  <base_dir> <new_dir> --owner USER --cell N --old TEXT --new TEXT
  python probe.py build  <base_dir> <new_dir> --owner USER --edits edits.json   # [[cell, old, new], ...]
  python probe.py verify <base_dir> <new_dir> [--owner USER]
  python probe.py selftest

A kernel dir holds one .ipynb plus kernel-metadata.json (as `kaggle kernels pull -m` writes it).
`build` copies the dir, applies each edit (old text must occur exactly once; also inside zlib+base64
or lzma+base85 packed cells), compiles the changed cells, rewrites the metadata (id/title/code_file,
drops the copied id_no), refuses notebooks over ~1 MB, then runs `verify`.
`verify` prints what changed vs the base and fails on the mistakes that cost real runs before.
"""
import argparse, base64, hashlib, json, lzma, os, re, shutil, sys, tempfile, zlib

NB_LIMIT = 1_000_000  # Kaggle push fails with a bare "400 Bad Request" above ~1 MB
CPU_IMAGE_HINT = 'gcr.io/kaggle-images/'  # the pinned CPU image silently runs "GPU" kernels on CPU


def nb_path(d):
    nbs = [f for f in os.listdir(d) if f.endswith('.ipynb')]
    assert len(nbs) == 1, f'{d}: expected one .ipynb, found {nbs}'
    return os.path.join(d, nbs[0])


def cell_src(nb, i):
    return ''.join(nb['cells'][i]['source'])


def replace_once(s, old, new, where):
    """Replace old->new in a cell, looking inside packed payloads when the plain text is absent."""
    if s.count(old) == 1:
        return s.replace(old, new)
    assert s.count(old) == 0, f'{where}: old text occurs {s.count(old)} times'
    m = re.search(r"b85decode\('([^']+)'\)", s)
    if m:  # lzma+b85 payload, often guarded by a sha256 assert of the code
        code = lzma.decompress(base64.b85decode(m.group(1)))
        t = code.decode('utf-8')
        assert t.count(old) == 1, f'{where}: old text count in packed code = {t.count(old)}'
        t = t.replace(old, new); compile(t, where, 'exec')
        nc = t.encode('utf-8')
        s = s.replace(m.group(1), base64.b85encode(lzma.compress(nc)).decode())
        oh = hashlib.sha256(code).hexdigest()
        if oh in s:
            s = s.replace(oh, hashlib.sha256(nc).hexdigest())
        return s
    m = re.search(r"(\w+_Z) = '([A-Za-z0-9+/=]+)'", s)
    assert m, f'{where}: old text not found and no packed payload'
    code = zlib.decompress(base64.b64decode(m.group(2))).decode('utf-8')
    assert code.count(old) == 1, f'{where}: old text count in packed code = {code.count(old)}'
    code = code.replace(old, new); compile(code, where, 'exec')
    return s.replace(m.group(2), base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode())


def compile_cell(src, where):
    # notebook magics/shell lines are not python; blank them before compile
    lines = ['' if l.lstrip().startswith(('!', '%')) else l for l in src.splitlines()]
    compile('\n'.join(lines), where, 'exec')


def build(base, new, owner, edits):
    if os.path.exists(new):
        sys.exit(f'refusing to overwrite existing {new} (pick a new slug; an old dir may hold another run)')
    shutil.copytree(base, new)
    for junk in ('queue.log',):
        p = os.path.join(new, junk)
        if os.path.exists(p):
            os.remove(p)
    slug = os.path.basename(os.path.normpath(new))
    src = nb_path(new); dst = os.path.join(new, f'{slug}.ipynb'); os.rename(src, dst)
    nb = json.load(open(dst, encoding='utf8'))
    for ci, old, new_t in edits:
        s = replace_once(cell_src(nb, ci), old, new_t, f'{slug}[cell {ci}]')
        compile_cell(s, f'{slug}[cell {ci}]')
        nb['cells'][ci]['source'] = s.splitlines(keepends=True)
    json.dump(nb, open(dst, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    mp = os.path.join(new, 'kernel-metadata.json'); md = json.load(open(mp, encoding='utf8'))
    md.pop('id_no', None)  # a copied id_no makes the push try to save into the original kernel -> 403
    md.update(id=f'{owner}/{slug}', title=slug, code_file=f'{slug}.ipynb')
    json.dump(md, open(mp, 'w', encoding='utf8'), indent=1)
    return verify(base, new, owner)


def verify(base, new, owner=None):
    A = json.load(open(nb_path(base), encoding='utf8'))['cells']
    B = json.load(open(nb_path(new), encoding='utf8'))['cells']
    ma = json.load(open(os.path.join(base, 'kernel-metadata.json'), encoding='utf8'))
    mb = json.load(open(os.path.join(new, 'kernel-metadata.json'), encoding='utf8'))
    problems = []
    changed = [i for i in range(min(len(A), len(B))) if A[i]['source'] != B[i]['source']]
    if len(A) != len(B):
        problems.append(f'cell count {len(A)} -> {len(B)} (fine only if you added/removed a cell on purpose)')
    for i, c in enumerate(B):
        if c.get('cell_type') == 'code':
            try:
                compile_cell(''.join(c['source']), f'cell {i}')
            except SyntaxError as e:
                problems.append(f'cell {i} does not compile: {e}')
    if 'id_no' in mb:
        problems.append('id_no present (copied from another kernel -> push 403)')
    if owner and not mb.get('id', '').startswith(owner + '/'):
        problems.append(f"id {mb.get('id')} is not under owner {owner}")
    if mb.get('code_file') != os.path.basename(nb_path(new)):
        problems.append(f"code_file {mb.get('code_file')} != notebook file name")
    if set(ma.get('dataset_sources', [])) - set(mb.get('dataset_sources', [])):
        problems.append('datasets dropped: ' + str(sorted(set(ma['dataset_sources']) - set(mb['dataset_sources']))))
    if mb.get('enable_gpu') and CPU_IMAGE_HINT in (mb.get('docker_image') or ''):
        problems.append('enable_gpu with the pinned CPU image: the run silently uses CPU')
    if mb.get('enable_gpu') != ma.get('enable_gpu') or mb.get('machine_shape') != ma.get('machine_shape'):
        problems.append(f"accelerator changed: {ma.get('enable_gpu')}/{ma.get('machine_shape')} -> {mb.get('enable_gpu')}/{mb.get('machine_shape')}")
    size = os.path.getsize(nb_path(new))
    if size >= NB_LIMIT:
        problems.append(f'notebook {size} bytes >= ~1 MB push limit')
    print(f"{mb.get('id')}: changed cells {changed}, {size} bytes, gpu={mb.get('enable_gpu')} {mb.get('machine_shape')}")
    for p in problems:
        print('  PROBLEM:', p)
    return not problems


def selftest():
    tmp = tempfile.mkdtemp()
    base = os.path.join(tmp, 'base')
    os.makedirs(base)
    packed = base64.b64encode(zlib.compress(b'X = 1\nY = 2\n', 9)).decode()
    nb = {'cells': [{'cell_type': 'code', 'source': ['A = 1\n']},
                    {'cell_type': 'code', 'source': [f"P_Z = '{packed}'\n"]}],
          'metadata': {}, 'nbformat': 4, 'nbformat_minor': 5}
    json.dump(nb, open(os.path.join(base, 'base.ipynb'), 'w'))
    json.dump({'id': 'me/base', 'id_no': 1, 'code_file': 'base.ipynb', 'enable_gpu': True,
               'dataset_sources': ['a/b']}, open(os.path.join(base, 'kernel-metadata.json'), 'w'))
    new = os.path.join(tmp, 'probe1')
    ok = build(base, new, 'me', [(0, 'A = 1', 'A = 2'), (1, 'Y = 2', 'Y = 3')])
    assert ok, 'build should verify clean'
    nb2 = json.load(open(nb_path(new)))
    assert cell_src(nb2, 0) == 'A = 2\n'
    code = zlib.decompress(base64.b64decode(re.search(r"'(.+)'", cell_src(nb2, 1)).group(1))).decode()
    assert code == 'X = 1\nY = 3\n', code
    md = json.load(open(os.path.join(new, 'kernel-metadata.json')))
    assert 'id_no' not in md and md['id'] == 'me/probe1' and md['code_file'] == 'probe1.ipynb'
    try:
        build(base, new, 'me', [])
        raise AssertionError('must refuse to overwrite')
    except SystemExit:
        pass
    shutil.rmtree(tmp)
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'verify', 'selftest'])
    ap.add_argument('base', nargs='?'); ap.add_argument('new', nargs='?')
    ap.add_argument('--owner'); ap.add_argument('--cell', type=int)
    ap.add_argument('--old'); ap.add_argument('--new', dest='new_text'); ap.add_argument('--edits')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        selftest()
    elif a.cmd == 'verify':
        sys.exit(0 if verify(a.base, a.new, a.owner) else 1)
    else:
        assert a.owner, '--owner is required'
        E = [tuple(e) for e in json.load(open(a.edits, encoding='utf8'))] if a.edits else [(a.cell, a.old, a.new_text)]
        sys.exit(0 if build(a.base, a.new, a.owner, E) else 1)
