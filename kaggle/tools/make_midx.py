r"""Copy of the public 0.479 notebook (alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill = baidalinadilzhan
'midx exact dedup fill'), optionally with our config-S GLACIER ensemble ported into its pinned 0.465 pipeline.

Changes to the source notebook (everything else verbatim):
  always: a run_manifest.json cell (for kaggle/tools/queue_runner.py verify) and the p464 working-dir cleanup cell.
  --ens:  the pinned pipeline (FROZEN_B64, cell 41 = their GLACIER cell) gets the make_p464 GLACIER ensemble (stock +
          ditygr/casmi26-glacier-ft2 best.pt + last.pt, timsTOF slot, raw mean) and GL_LAM --gl-lam; FROZEN_SHA256 is
          recomputed. The wrapper code goes into the same cell, so their FROZEN_STAGE cell numbers stay valid.

python kaggle/tools/make_midx.py <name> [--ens] [--gl-lam 1.0] [--push]
  -> kaggle/<name>/casmi26-<name>.ipynb + kernel-metadata.json
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import re
import subprocess

from make_p464 import ENS, WRAP, edit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'ref_notebooks', 'midx479')
SRC_NB = os.path.join(SRC, 'casmi26-lb-0-479-midx-exact-dedup-fill.ipynb')

MANIFEST = r'''# ditygr: run manifest for our queue runner (GPU check)
import json as _j, time as _t, torch as _torch
_j.dump(dict(gpu=bool(_torch.cuda.is_available()), n_errors=0, secs=None, t=_t.time()), open('/kaggle/working/run_manifest.json', 'w'))
print('ditygr manifest: gpu', _torch.cuda.is_available(), flush=True)
'''

CLEAN = r'''# ditygr: keep the notebook output small (thousands of work files make Kaggle's output listing fail with 429):
# remove every working sub-folder at the very end; top-level files (submission.csv, logs, reports) stay.
import os as _o, shutil as _s
for _d in _o.listdir('/kaggle/working'):
    _p = _o.path.join('/kaggle/working', _d)
    if _o.path.isdir(_p) and not _o.path.islink(_p):
        _s.rmtree(_p, ignore_errors=True)
print('ditygr cleanup: working dir', sorted(_o.listdir('/kaggle/working')))
'''


def patch_frozen(raw, gl_lam, gl_only=None):
    f = json.loads(raw)
    i41 = next(i for i, c in enumerate(f['cells']) if 'GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}' in ''.join(c['source']))
    s = ''.join(f['cells'][i41]['source'])
    s = edit(s, "changed_vs_ice_top1=0), 1.0, 4000\n", f"changed_vs_ice_top1=0), {gl_lam!r}, 4000   # ditygr: GL_LAM (source 1.0)\n"
             f"P464_GL_ENS = True\nP464_GL_EXTRA = {[gl_only] if gl_only else []!r}\n")
    anchor = ("    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'\n"
              "    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')\n")
    ens = ENS
    if gl_only:   # replace stock GLACIER by the one checkpoint (molecules it misses keep their stock scores)
        ens = edit(ens, '_p_members = [(GL_SCORES, 1.0)]', '_p_members = []   # ditygr: --gl-only, stock dropped')
        ens = edit(ens, "['casmi26-glacier-ft2/**/best.pt', 'casmi26-glacier-ft2/**/last.pt'] + P464_GL_EXTRA", 'P464_GL_EXTRA')
    s = edit(s, anchor, anchor + ens)
    wrap = '# ditygr: GLACIER runner wrapper from v72 c14c (fine-tuned checkpoint + timsTOF slot)\nimport os, json\n' + \
        open(WRAP, encoding='utf-8').read() + '\n'
    f['cells'][i41]['source'] = (wrap + s).splitlines(keepends=True)
    return json.dumps(f, ensure_ascii=False).encode('utf-8'), i41


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--ens', action='store_true')
    ap.add_argument('--gl-lam', type=float, default=1.0)
    ap.add_argument('--gl-only', help='kernel slug whose output best.pt REPLACES stock GLACIER (implies --ens)')
    ap.add_argument('--push', action='store_true')
    a = ap.parse_args()
    a.ens = a.ens or bool(a.gl_only)
    nb = json.load(open(SRC_NB, encoding='utf-8'))
    cells = nb['cells']
    note = 'verbatim'
    if a.ens:
        i10 = next(i for i, c in enumerate(cells) if 'FROZEN_B64 = ' in ''.join(c['source']))
        s = ''.join(cells[i10]['source'])
        m_b64 = re.search(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", s, re.M)
        m_sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", s, re.M)
        raw = base64.b64decode(m_b64.group(1))
        assert hashlib.sha256(raw).hexdigest() == m_sha.group(1)
        new, i41 = patch_frozen(raw, a.gl_lam, a.gl_only and f'{a.gl_only.split("/")[-1]}/**/best.pt')
        sha = hashlib.sha256(new).hexdigest()
        s = s[:m_sha.start(1)] + sha + s[m_sha.end(1):m_b64.start(1)] + base64.b64encode(new).decode() + s[m_b64.end(1):]
        cells[i10]['source'] = s.splitlines(keepends=True)
        note = (f'with stock GLACIER REPLACED by {a.gl_only} best.pt' if a.gl_only else
                '+ ditygr GLACIER ensemble (stock + ft2 best + ft2 last)') + f' in frozen cell {i41}, GL_LAM {a.gl_lam}'
        print('frozen patched | cell', i41, '| sha', sha[:12])
    for src, cid in ((MANIFEST, 'ditygr-manifest'), (CLEAN, 'ditygr-clean')):
        c = copy.deepcopy(next(c for c in cells if c['cell_type'] == 'code'))
        c['source'] = src.splitlines(keepends=True); c['outputs'] = []; c['execution_count'] = None; c['id'] = cid
        cells.append(c)
    head = copy.deepcopy(cells[0]); head['id'] = 'ditygr-head'
    head['source'] = [f'# ditygr {a.name}: public 0.479 MIDX notebook {note}\n\n',
                      'Source: alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill (baidalinadilzhan midx exact dedup fill), '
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
    if a.ens:
        meta['kernel_sources'] = sorted(set(meta.get('kernel_sources') or []) | {a.gl_only or 'ditygr/casmi26-glacier-ft2'})
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=2)
    print('built', out, '|', note, '| cells', len(cells))
    if a.push:
        r = subprocess.run(['kaggle', 'kernels', 'push', '-p', out], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONUTF8='1'))   # the notebook has non-cp1252 characters
        print(r.stdout[-400:], r.stderr[-400:])


if __name__ == '__main__':
    main()
