"""Multi-edit probe on cell 41. usage: python kaggle/tools/mkmulti.py <base> <slug> <edits.json>  (edits = [[old,new],...], each old must occur once)"""
import json, shutil, os, sys, glob
base, slug, ef = sys.argv[1:4]
K = 'kaggle/'
shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
for f in glob.glob(f'{K}{slug}/queue.log'): os.remove(f)
src = glob.glob(f'{K}{slug}/*.ipynb')[0]; p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(src, p)
nb = json.load(open(p, encoding='utf8')); s = ''.join(nb['cells'][41]['source'])
for old, new in json.load(open(ef, encoding='utf8')):
    assert s.count(old) == 1, (slug, s.count(old), old[:80])
    s = s.replace(old, new)
compile(s, slug, 'exec')
nb['cells'][41]['source'] = s.splitlines(keepends=True)
json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
sz = os.path.getsize(p); assert sz < 1_000_000, sz
print(slug, sz, 'ok')
