r"""Copy of the public 0.480 notebook (alexchilton/casmi26-lb-0-480-neural-ensemble = bgunshui '480 neural ensemble')
with our retrained neural scorers (ditygr/casmi26-nn2-sK, same kit + recipe, new seeds) added to its 'ours' side.

Source: ranks 2-25 use 0.5 z(public neural) + 0.5 z(bgunshui retrained neural).
Here:   0.5 z(public neural) + 0.5 z(mean of z over bgunshui + every attached nn2 model).
Everything else verbatim, plus the run_manifest.json and working-dir cleanup cells of make_midx.

python kaggle/tools/make_nnens.py <name> --seeds 1 3 4 [--push]
  -> kaggle/<name>/casmi26-<name>.ipynb + kernel-metadata.json
"""
import argparse
import copy
import json
import os
import subprocess

from make_midx import CLEAN, MANIFEST
from make_p464 import edit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'ref_notebooks', 'alexchilton_casmi26-lb-0-480-neural-ensemble')
SRC_NB = os.path.join(SRC, 'casmi26-lb-0-480-neural-ensemble.ipynb')

OLD_SKIP = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):\n"
NEW_SKIP = ("        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or any(_m in str(_p) for _m in @MATCH@):"
            "   # ditygr: our retrained models are extra members\n")

OLD_ENS = """    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    def _z(_s):
        _g = _s.groupby(level=0)
        return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))
    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)
"""
NEW_ENS = """    # ---- ditygr: score every attached nn2 model (our retrained seeds) and add it to the 'ours' side ----
    from pathlib import Path as _P
    _files = [ROOT / 'neural_ours.parquet']
    _nn2 = sorted(p for p in _P('/kaggle/input').rglob('final_model.pt')
                  if any(_m in str(p) for _m in @MATCH@) and 'kit_staged' not in str(p) and (p.parent / 'config_used.json').is_file())
    print('NN2 models found', len(_nn2), [str(p) for p in _nn2], flush=True)
    for _k, _p in enumerate(_nn2):
        _d = _P(f'/kaggle/working/nn2_bundle_{_k}'); _d.mkdir(parents=True, exist_ok=True)
        for _n in ('model.py', 'features.py', 'config.json'):
            shutil.copy2(_P(PUB_BUNDLE) / _n, _d / _n)
        shutil.copy2(_p, _d / 'final_model.pt')
        BUNDLE = str(_d)
        if score_final_lists():
            shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / f'neural_nn2_{_k}.parquet')
            _files.append(ROOT / f'neural_nn2_{_k}.parquet')
        else:
            print('NN2 model failed, skipped:', _p, flush=True)
    BUNDLE = OURS_BUNDLE
    _bs = [_pd.read_parquet(f).set_index(['molecule_id', 'smiles']).reindex(_a.index) for f in _files]
    def _z(_s):
        _g = _s.groupby(level=0)
        return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    _zo = sum(_z(_b['neural_score'].fillna(0.0)) for _b in _bs) / len(_bs)
    _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_zo)
    for _c in ('neural_cos', 'neural_fp', 'neural_std'):
        _a[_c] = 0.5 * _a[_c] + 0.5 * sum(_b[_c].fillna(0.0) for _b in _bs) / len(_bs)
    _ok = _a['neural_ok'].astype(bool)
    for _b in _bs:
        _ok = _ok & _b['neural_ok'].fillna(False).astype(bool)
    _a['neural_ok'] = _ok
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print(f'ENSEMBLE neural = 0.5*z(public) + 0.5*z(mean z of {len(_bs)} retrained models)', flush=True)
"""


ICE = r'''# ditygr: hjyact timsTOF ICEBERG overlay (MIT; ICEBERG fine-tuned on the competition timsTOF spectra). It only permutes
# ranks 1..N of submission.csv by 1/(3+r_list) + w/(3+r_ice) and leaves the file untouched on any error.
import glob as _g, os as _o, subprocess as _sp, sys as _sy
try:
    _r = sorted(_g.glob('/kaggle/input/**/run_ice.py', recursive=True), key=len)
    assert _r, 'run_ice.py not attached'
    # run_ice.py installs every wheel next to it; its RDKit fallback is cp313-only and breaks pip on this Python 3.12
    # image (which has RDKit already), so run it from a copy that links everything except that wheel.
    _src, _dst = _o.path.dirname(_r[0]), '/tmp/ice_pkg'
    _o.makedirs(_dst, exist_ok=True)
    for _n in _o.listdir(_src):
        if not (_n.startswith('rdkit') and _n.endswith('.whl')) and not _o.path.exists(f'{_dst}/{_n}'):
            _o.symlink(f'{_src}/{_n}', f'{_dst}/{_n}')
    _p = _sp.run([_sy.executable, f'{_dst}/run_ice.py', '/kaggle/working/submission.csv'], capture_output=True, text=True,
                 env={**_o.environ, 'ICE_W': '@W@', 'ICE_TOPN': '@N@', 'ICE_MODE': 'free', 'ICE_CKPT': 'tims_ft3,tims_ft2'})
    print((_p.stdout + _p.stderr)[-3000:], flush=True)
    assert _p.returncode == 0 and 'ICE_OVERLAY ok' in _p.stdout, f'rc {_p.returncode}'
except Exception as _e:
    print('ICE FAILED (submission.csv unchanged):', repr(_e)[:300], flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--seeds', type=int, nargs='*', default=[], help='nn2 seeds to add (none = source ensemble)')
    ap.add_argument('--set', nargs='*', default=[], help="python statements appended to the config cell, e.g. \"CUSTOM['w_mid']=0.9\"")
    ap.add_argument('--extra', nargs='*', default=[], help="extra retrained scorers on the ours side: KERNEL=PATHPART, e.g. "
                    "ditygr/casmi26-synth-train2=casmi26-synth-train2/out_ssynth/ (final_model.pt + config_used.json)")
    ap.add_argument('--gl-only', help='kernel slug whose output best.pt REPLACES stock GLACIER in the frozen pipeline')
    ap.add_argument('--ice', action='store_true', help='re-order the final answers with the timsTOF ICEBERG overlay')
    ap.add_argument('--ice-w', type=float, default=0.5)
    ap.add_argument('--ice-n', type=int, default=20)
    ap.add_argument('--src', help='base notebook folder relative to the repo (default: the public 0.480 notebook)')
    ap.add_argument('--push', action='store_true')
    a = ap.parse_args()
    global SRC, SRC_NB
    if a.src:   # another base notebook folder (e.g. kaggle/p482): one .ipynb + kernel-metadata.json
        SRC = os.path.join(ROOT, a.src)
        SRC_NB = next(os.path.join(SRC, f) for f in os.listdir(SRC) if f.endswith('.ipynb'))
    nb = json.load(open(SRC_NB, encoding='utf-8'))
    cells = nb['cells']
    match = (['casmi26-nn2-s'] if a.seeds else []) + [m for _, m in (x.split('=', 1) for x in a.extra)]
    if match:
        i = next(i for i, c in enumerate(cells) if '_swap_to_ours' in ''.join(c['source']) and c['cell_type'] == 'code')
        s = ''.join(cells[i]['source'])
        s = edit(edit(s, OLD_SKIP, NEW_SKIP.replace('@MATCH@', repr(tuple(match)))), OLD_ENS,
                 NEW_ENS.replace('@MATCH@', repr(tuple(match))))
        cells[i]['source'] = s.splitlines(keepends=True)
    if a.gl_only:   # same frozen 0.465 pipeline as midx479: reuse make_midx's GLACIER patch (stock -> one checkpoint)
        import base64, hashlib, re
        from make_midx import patch_frozen
        i = next(i for i, c in enumerate(cells) if 'FROZEN_B64 = ' in ''.join(c['source']))
        s = ''.join(cells[i]['source'])
        m_b64 = re.search(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", s, re.M)
        m_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", s, re.M)
        raw = base64.b64decode(m_b64.group(1))
        assert hashlib.sha256(raw).hexdigest() == m_sha.group(1)
        new, i41 = patch_frozen(raw, 1.0, f'{a.gl_only.split("/")[-1]}/**/best.pt')
        sha = hashlib.sha256(new).hexdigest()
        s = s[:m_sha.start(1)] + sha + s[m_sha.end(1):m_b64.start(1)] + base64.b64encode(new).decode() + s[m_b64.end(1):]
        cells[i]['source'] = s.splitlines(keepends=True)
        print('frozen patched | cell', i41, '| sha', sha[:12])
    if a.set:
        i = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code' and "VARIANT = 'CUSTOM'" in ''.join(c['source']))
        s = ''.join(cells[i]['source']).rstrip('\n') + '\n\n# ditygr overrides\n' + '\n'.join(a.set) + '\n'
        cells[i]['source'] = s.splitlines(keepends=True)
    extra = [(ICE.replace('@W@', str(a.ice_w)).replace('@N@', str(a.ice_n)), 'ditygr-ice')] if a.ice else []
    for src, cid in extra + [(MANIFEST, 'ditygr-manifest'), (CLEAN, 'ditygr-clean')]:
        c = copy.deepcopy(next(c for c in cells if c['cell_type'] == 'code'))
        c['source'] = src.splitlines(keepends=True); c['outputs'] = []; c['execution_count'] = None; c['id'] = cid
        cells.append(c)
    note = ' '.join(([f'+ ditygr retrained neural scorers nn2 seeds {a.seeds} on the ours side (mean z)'] if a.seeds else [])
                    + ([f'+ config overrides {a.set}'] if a.set else [])
                    + ([f'+ hjyact timsTOF ICEBERG overlay (w {a.ice_w}, top {a.ice_n})'] if a.ice else [])
                    + ([f'+ stock GLACIER REPLACED by {a.gl_only} best.pt'] if a.gl_only else [])
                    + ([f'+ extra retrained scorers on the ours side (mean z): {a.extra}'] if a.extra else [])) or 'verbatim'
    head = copy.deepcopy(cells[0]); head['id'] = 'ditygr-head'
    head['source'] = [f'# ditygr {a.name}: public 0.480 neural ensemble notebook {note}\n\n',
                      'Source: alexchilton/casmi26-lb-0-480-neural-ensemble (bgunshui 480 neural ensemble), '
                      'all credits and licences below unchanged.\n']
    cells.insert(0, head)
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []; c['execution_count'] = None
    out = os.path.join(ROOT, 'kaggle', a.name)
    os.makedirs(out, exist_ok=True)
    slug = f'casmi26-{a.name}'
    json.dump(nb, open(os.path.join(out, f'{slug}.ipynb'), 'w', encoding='utf-8', newline='\n'), indent=1, ensure_ascii=False)
    meta = json.load(open(os.path.join(SRC, 'kernel-metadata.json'), encoding='utf-8'))
    meta.pop('id_no', None)
    meta.update(id=f'ditygr/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb', is_private=True, keywords=[])
    meta['kernel_sources'] = sorted(set(meta.get('kernel_sources') or []) | {f'ditygr/casmi26-nn2-s{k}' for k in a.seeds})
    if a.ice:
        meta['dataset_sources'] = meta['dataset_sources'] + ['hjyact/casmi26-timstof-iceberg']
    if a.gl_only:
        meta['kernel_sources'] = sorted(set(meta['kernel_sources']) | {a.gl_only})
    if a.extra:
        meta['kernel_sources'] = sorted(set(meta['kernel_sources']) | {k for k, _ in (x.split('=', 1) for x in a.extra)})
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=2)
    print('built', out, '|', note, '| cells', len(cells))
    if a.push:
        r = subprocess.run(['kaggle', 'kernels', 'push', '-p', out], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONUTF8='1'))
        print(r.stdout[-400:], r.stderr[-400:])


if __name__ == '__main__':
    main()
