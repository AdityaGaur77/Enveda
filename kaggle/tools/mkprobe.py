"""One-change probe from a base notebook. Handles plain cells and zlib+base64 packed cells.
usage: python kaggle/tools/mkprobe.py <base> <slug> <cell_idx> <old> <new>   (run from repo root)"""
import json, shutil, os, re, sys, zlib, base64
base, slug, ci, old, new = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
K = 'kaggle/'
shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
src_nb = [f for f in os.listdir(K + slug) if f.endswith('.ipynb')][0]
p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(f'{K}{slug}/{src_nb}', p)
nb = json.load(open(p, encoding='utf8')); s = ''.join(nb['cells'][ci]['source'])
if s.count(old) == 1:
    s = s.replace(old, new)
elif 'b85decode(' in s:  # lzma+b85 packed cell guarded by a sha256 assert
    import lzma, hashlib
    m = re.search(r"b85decode\('([^']+)'\)", s)
    code = lzma.decompress(base64.b85decode(m.group(1)))
    old_hash = hashlib.sha256(code).hexdigest(); t = code.decode('utf-8')
    assert t.count(old) == 1, f'old text count in packed code = {t.count(old)}'
    t = t.replace(old, new); compile(t, slug, 'exec'); nb_code = t.encode('utf-8')
    s = s.replace(m.group(1), base64.b85encode(lzma.compress(nb_code)).decode())
    assert s.count(old_hash) == 1; s = s.replace(old_hash, hashlib.sha256(nb_code).hexdigest())
else:  # packed cell: one '<name>_Z = '<b64>'' payload
    m = re.search(r"(\w+_Z) = '([A-Za-z0-9+/=]+)'", s); assert m, 'old text not found and no packed payload'
    code = zlib.decompress(base64.b64decode(m.group(2))).decode('utf-8')
    assert code.count(old) == 1, f'old text count in packed code = {code.count(old)}'
    code = code.replace(old, new); compile(code, slug, 'exec')
    s = s.replace(m.group(2), base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode())
compile(s, slug, 'exec')
nb['cells'][ci]['source'] = s.splitlines(keepends=True)
json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
sz = os.path.getsize(p); assert sz < 1_000_000, sz
print(slug, sz, 'ok')
