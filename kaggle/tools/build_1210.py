"""Build the 12-10 test notebooks that are not one-line probes: p531a1, p531lo, p531fl2 (co3 + dpt), p531ft (fill ranks 20-25).
Run from repo root: python kaggle/tools/build_1210.py"""
import json, shutil, os, subprocess, sys
K = 'kaggle/'

def load(slug): p = f'{K}{slug}/casmi26-{slug}.ipynb'; return p, json.load(open(p, encoding='utf8'))
def save(slug, p, nb):
    for c in nb['cells']:
        if c['cell_type'] == 'code': compile(''.join(c['source']), slug, 'exec')
    json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    md = json.load(open(f'{K}{slug}/kernel-metadata.json')); md.pop('id_no', None)
    md.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26-{slug}', code_file=f'casmi26-{slug}.ipynb')
    json.dump(md, open(f'{K}{slug}/kernel-metadata.json', 'w'), indent=1)
    sz = os.path.getsize(p); assert sz < 1_000_000, (slug, sz); print(slug, sz, len(nb['cells']), 'cells ok')
def copy(base, slug):
    shutil.rmtree(K + slug, ignore_errors=True); shutil.copytree(K + base, K + slug)
    os.rename(f'{K}{slug}/casmi26-{base}.ipynb', f'{K}{slug}/casmi26-{slug}.ipynb')
def code_cell(src): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}
def mk(base, slug, ci, old, new): subprocess.run([sys.executable, 'kaggle/tools/mkprobe.py', base, slug, str(ci), old, new], check=True)

# ---------- p531a1: analog answer -> rank 1 on the most confident lists, after STRAT and the neural swap ----------
A1 = r'''# ===== ours (p531a1): analog-channel answer -> rank 1 on the A1_K most confident analog lists (runs after STRAT + swap) =====
# Same eligibility as e160 AN2 (direct < 0.80, ranker logit >= -0.5), ranked by logit; skips library-matched lists (lib >= 0.825).
# Old leader goes to rank 2. Any error -> submission.csv unchanged. Commit run = dry run (audit only).
import json as _a1j, os as _a1o, traceback as _a1tb, pandas as _a1pd
A1_K = 10
_a1_audit = {'k': A1_K, 'eligible': 0, 'fired': 0, 'already_top': 0, 'moved': 0, 'inserted': 0, 'lib_skip': 0, 'reason': None}
try:
    _a1w = '/kaggle/working'
    _a1rr = bool(_a1o.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    from rdkit import Chem as _a1C
    def _a1k(s):
        m = _a1C.MolFromSmiles(s); return _a1C.MolToInchiKey(m)[:14] if m is not None else None
    _a1A = _a1j.load(open(_a1w + '/analog_cands.json', encoding='utf-8'))
    _a1s = _a1pd.read_csv(_a1w + '/submission.csv', dtype=str, keep_default_na=False)
    _a1col = 'smiles' if 'smiles' in _a1s.columns else _a1s.columns[1]
    try:
        _a1lib = _c2_libmax(_a1w, globals())
    except Exception:
        _a1lib = {}
    _a1el = []
    for _m in _a1s.molecule_id.astype(str):
        _a = _a1A.get(_m)
        if not _a or float(_a.get('direct', 1.0)) >= 0.80 or not _a.get('cands'):
            continue
        _ka, _pra = max(_a['cands'].items(), key=lambda kv: kv[1])
        _sa = (_a.get('smiles') or {}).get(_ka)
        if not _sa or ';' in str(_sa) or float(_pra) < -0.5:
            continue
        if _a1lib.get(_m, 0.0) >= 0.825:
            _a1_audit['lib_skip'] += 1; continue
        _a1el.append((float(_pra), _m, str(_sa)))
    _a1el.sort(reverse=True)
    _a1_audit['eligible'] = len(_a1el)
    _a1new = dict(zip(_a1s.molecule_id.astype(str), _a1s[_a1col]))
    _a1f = []
    for _pra, _m, _sa in _a1el:
        if len(_a1f) >= A1_K:
            break
        _L = [t for t in _a1new[_m].split(';') if t]
        if not _L:
            continue
        _ks = [_a1k(t) for t in _L]; _kk = _a1k(_sa)
        if _kk is None:
            continue
        if _kk == _ks[0]:
            _a1_audit['already_top'] += 1; continue
        if _kk in _ks:
            _j = _ks.index(_kk); _t = _L.pop(_j); _a1_audit['moved'] += 1
        else:
            _t = _sa; _L = _L[:24]; _a1_audit['inserted'] += 1
        _L = [_t] + _L
        assert len(set(_L)) == len(_L) and len(_L) <= 25
        _a1new[_m] = ';'.join(_L); _a1f.append(dict(mid=_m, logit=round(_pra, 3), new=_t))
    _a1_audit['fired'] = len(_a1f); _a1_audit['fires'] = _a1f
    if _a1rr and _a1f:
        _a1s[_a1col] = [_a1new[m] for m in _a1s.molecule_id.astype(str)]
        _a1s.to_csv(_a1w + '/submission.csv', index=False)
except Exception:
    _a1_audit['reason'] = _a1tb.format_exc()[-800:]
_a1j.dump(_a1_audit, open('/kaggle/working/a1_audit.json', 'w'), indent=1, default=str)
print('[a1]', {k: v for k, v in _a1_audit.items() if k != 'fires'}, flush=True)
'''
copy('p531s', 'p531a1'); p, nb = load('p531a1')
assert 'NEURAL RANK-1' in ''.join(nb['cells'][41]['source'])
nb['cells'].insert(42, code_cell(A1)); save('p531a1', p, nb)

# ---------- p531lo: all four rank-2..25-only stages off together ----------
mk('p531s', '_lo1', 2, 'ENABLE_P5_TAIL = True', 'ENABLE_P5_TAIL = False')
mk('_lo1', '_lo2', 2, 'ENABLE_FR325 = True', 'ENABLE_FR325 = False')
mk('_lo2', '_lo3', 2, 'ENABLE_N1C_DL1 = True', 'ENABLE_N1C_DL1 = False')
mk('_lo3', 'p531lo', 37, '_an2_elig[:int(round(0.5 * len(_an2_elig)))]', '_an2_elig[:0]')
for t in ('_lo1', '_lo2', '_lo3'): shutil.rmtree(K + t)

# ---------- p531fl2: co3 (COCONUT weak 2-25) + dpt (PubChem 23-25) in one notebook ----------
copy('p531co3', 'p531fl2'); p, nb = load('p531fl2'); _, dpt = load('p531dpt')
c = ''.join(dpt['cells'][42]['source'])
assert c.count("open('/kaggle/working/dp_mod.py', 'w')") == 1 and c.count('    import dp_mod\n') == 1
c = c.replace("/kaggle/working/dp_mod.py", "/kaggle/working/dp_mod2.py").replace('    import dp_mod\n', '    import dp_mod2 as dp_mod\n')
c = c.replace("cell 41 wrote it", "the co3 cell wrote it")
nb['cells'].insert(43, code_cell(c))
md = json.load(open(f'{K}p531fl2/kernel-metadata.json'))
md['dataset_sources'] = sorted(set(md['dataset_sources']) | set(json.load(open(f'{K}p531dpt/kernel-metadata.json'))['dataset_sources']))
json.dump(md, open(f'{K}p531fl2/kernel-metadata.json', 'w'), indent=1)
save('p531fl2', p, nb)

# ---------- p531ft: PubChem deep fill at ranks 20-25 on all lists ----------
mk('p531dpt', 'p531ft', 42, 'DP_SLOTS = (23, 24, 25) ', 'DP_SLOTS = (20, 21, 22, 23, 24, 25) ')
