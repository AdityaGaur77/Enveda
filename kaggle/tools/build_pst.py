"""p531pst = p531r2b + PS-T: confident test molecules (library_max >= 0.825) lend their own consensus spectra to the
VT parent-spectrum term for the pool structure equal to their rank 1 (Graphify R7 lead). Edit = vt_runner.py inside
cell 34 (_VT_FILES base64, inside the lzma+b85 cell with a sha256 assert). Fail-safe: own try/except, plain PS kept."""
import ast, base64, json, lzma, os, re, subprocess, sys
b = json.load(open([os.path.join('kaggle/p531r2b', f) for f in os.listdir('kaggle/p531r2b') if f.endswith('.ipynb')][0], encoding='utf8'))
cell = ''.join(b['cells'][34]['source'])
code = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", cell).group(1))).decode('utf-8')
i = code.index('_VT_FILES = '); j = code.index('\n', i); files = ast.literal_eval(code[i + 12:j])
old_b64 = files['vt_runner.py']; run = base64.b64decode(old_b64).decode('utf-8')
ANCHOR = "            vc._PS = dict(lib=_lib, pk=_pk, w=float(PS.get('w', 2.0)), minm=int(PS.get('minm', 4)))\n"
assert run.count(ANCHOR) == 1
PST = """            try:   # PS-T (p531pst): confident test molecules lend their own spectra to the pool parent equal to their rank 1
                _ev = os.path.join(os.path.dirname(os.path.abspath(SUB)), 'frozen_candidate_evidence.parquet')
                _lmx = pd.read_parquet(_ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
                _ck = {}
                for _m, _v in _lmx.items():
                    _L = TOWER.get(str(_m))
                    if _v is not None and float(_v) >= 0.825 and _L:
                        _k0 = chem.score_key(_L[0])
                        if _k0:
                            _ck[_k0] = str(_m)
                _qs = {str(_m): _q for _m, _q in PSQ.items()}
                _pm2 = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'key'])
                _pm2 = _pm2[_pm2.key.isin(set(_ck))]
                _npst = 0
                for _p, _k in zip(_pm2.pid.values, _pm2.key.values):
                    _mq = _qs.get(_ck.get(_k))
                    if not _mq or int(_p) in _pk:
                        continue
                    _tk = 'PST:' + _ck[_k]
                    for _ad, _c in _mq.items():
                        _lib[(_tk, _ad)] = _c
                    _pk[int(_p)] = _tk; _npst += 1
                print(f'PS-T: {len(_ck)} confident molecules, {_npst} pool parents given a test spectrum', flush=True)
            except Exception:
                import traceback; traceback.print_exc(); print('PS-T FAILED: plain PS kept', flush=True)
"""
run2 = run.replace(ANCHOR, PST + ANCHOR); compile(run2, 'vt_runner', 'exec')
new_b64 = base64.b64encode(run2.encode('utf-8')).decode()
import hashlib, shutil
K = 'kaggle/'; slug = 'p531pst'
shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + 'p531r2b', K + slug)
src = [f for f in os.listdir(K + slug) if f.endswith('.ipynb')][0]
p = f'{K}{slug}/casmi26-{slug}.ipynb'; os.rename(f'{K}{slug}/{src}', p)
nb = json.load(open(p, encoding='utf8')); s = ''.join(nb['cells'][34]['source'])
m = re.search(r"b85decode\('([^']+)'\)", s); raw = lzma.decompress(base64.b85decode(m.group(1)))
assert raw.decode('utf-8') == code; old_hash = hashlib.sha256(raw).hexdigest()
assert code.count(old_b64) == 1; code2 = code.replace(old_b64, new_b64); compile(code2, slug, 'exec'); nb_code = code2.encode('utf-8')
s = s.replace(m.group(1), base64.b85encode(lzma.compress(nb_code)).decode())
assert s.count(old_hash) == 1; s = s.replace(old_hash, hashlib.sha256(nb_code).hexdigest()); compile(s, slug, 'exec')
nb['cells'][34]['source'] = s.splitlines(keepends=True)
json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
# round-trip check: decode what we wrote and confirm the runner carries PS-T
chk = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", ''.join(json.load(open(p, encoding='utf8'))['cells'][34]['source'])).group(1))).decode()
k = chk.index('_VT_FILES = '); f2 = ast.literal_eval(chk[k + 12:chk.index('\n', k)])
assert 'PS-T (p531pst)' in base64.b64decode(f2['vt_runner.py']).decode()
print(slug, os.path.getsize(p), 'ok')
