"""Patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (public 0.514): GLACIER forward-simulated cosine term
for the top-10 VT channel rows of positive-mode molecules, added to the channel score before the merge.

P_GLSIM = [(old, new), ...]: every old must occur EXACTLY ONCE in the notebook (verified below, counts printed).
The inserted block reuses cell 29's GLACIER stack (gl_fuse.run_gl over gl_runner.py + the pre-built
/kaggle/working/ice_site; H1N1 query policy with the frozen constants) and fails closed: any error, a missing
site, no GPU or an exhausted budget keeps the channel records exactly as the runner wrote them. Total budget
cap 1200 s. Also runs a LOCAL DRY RUN on 3 molecules (fiora_venv python: torch/einops; site='none', device=cpu).

Run:  work/fiora_venv/Scripts/python.exe -X utf8 analysis/deepseek/patch_glsim.py
"""
import ast
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NB_PATH = os.path.join(ROOT, "kaggle", "p514-kz", "casmi26-p514-kz.ipynb")
OUT_DIR = os.path.join(HERE, "out_class3")
VT_LISTS = os.path.join(ROOT, "analysis", "selfcal", "work", "npl05c_live", "vt_lists.json")
TEST_PARQUET = os.path.join(ROOT, "data", "test.parquet")
GL_PKG = os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-glacier")

OLD = """    R = json.load(open(out))
    assert R, 'vt_runner returned nothing'
    new, changed, firsts, bad = [], 0, [], 0
"""

INSERT = '''    # ===== glsim: GLACIER forward-simulated cosine term for the top-10 VT rows (ours 12-01; analysis/deepseek/glsim_patch.md) =====
    # Reuses the ICE+GL cell's GLACIER stack (gl_fuse.run_gl over gl_runner.py; site = the frozen pipeline's
    # /kaggle/working/ice_site; H1N1 query policy = real [M+H]+ spectra, else relabelled [M+NH4]+/[M-H2O+H]+
    # proxies with the frozen constants). s_i <- s_i + W * z(cos(query, GLACIER sim)) for the top-N channel rows
    # of positive-mode molecules, then the top-N are re-sorted by the updated s (stable) so the merge's score
    # rule and fill block see the new priority. Fail closed: any error, a missing site, no GPU or an exhausted
    # budget keeps the channel records exactly as the runner wrote them. Total budget cap 1200 s.
    _GLSIM = {'N': 10, 'W': 0.5, 'BUDGET_S': 1200.0, 'SITE': '/kaggle/working/ice_site', 'DEVICE': 'cuda',
              'PKG_GLOB': '/kaggle/input/**/gl_runner.py', 'WORK': '/kaggle/working/glsim_work'}
    def _vt_glsim(R, test):
        import torch
        t0 = time.time()
        dev = _GLSIM.get('DEVICE', 'cuda')
        if dev == 'cuda' and not torch.cuda.is_available():
            return 0, 'no gpu'
        site = _GLSIM['SITE']
        if site != 'none' and not os.path.exists(os.path.join(site, '.ice_site_ok')):
            return 0, 'simulator site missing'
        hits = [p for p in sorted(glob.glob(_GLSIM['PKG_GLOB'], recursive=True), key=len) if 'glacier' in p.lower()]
        if not hits:
            return 0, 'glacier package not attached'
        pkg = os.path.dirname(hits[0])
        sys.path.insert(0, pkg)
        import gl_fuse
        te = pd.read_parquet(test)
        te = te[te.ionization_mode.astype(str).str.lower().str.startswith('pos')]
        if not len(te):
            return 0, 'no positive-mode spectra'
        _PROTON, _NH4, _H2O, _CUT = 1.007276, 18.033823, 18.010565, 1.5
        by_mid = {str(k): v for k, v in te.groupby('molecule_id', sort=False)}
        items, keep = [], []
        for mid, d in R.items():
            rows = by_mid.get(str(mid))
            if rows is None or not d.get('smiles'):
                continue
            spectra = []
            for r in rows.itertuples():
                mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
                prec = float(r.precursor_mz); ad = str(r.adduct)
                if ad == '[M+H]+':
                    spectra.append(dict(mz=mz.tolist(), it=it.tolist(), prec=prec, adduct='[M+H]+', mode='positive'))
                elif ad == '[M+NH4]+' and prec > _NH4:
                    M = prec - _NH4; cut = M + _PROTON - _CUT
                    k2 = (mz < cut) & (it > 0)
                    if k2.any():
                        spectra.append(dict(mz=mz[k2].tolist(), it=it[k2].tolist(), prec=M + _PROTON,
                                            adduct='[M+H]+', mode='positive'))
                elif ad == '[M-H2O+H]+':
                    cut = prec - _CUT
                    k2 = (mz < cut) & (it > 0)
                    if k2.any():
                        spectra.append(dict(mz=mz[k2].tolist(), it=it[k2].tolist(), prec=prec + _H2O,
                                            adduct='[M+H]+', mode='positive'))
            if spectra:
                items.append(dict(mid=str(mid), cands=[str(s) for s in d['smiles'][:_GLSIM['N']]],
                                  spectra=spectra[:8]))
                keep.append(str(mid))
        if not items:
            return 0, 'no positive-mode molecules with spectra'
        left = _GLSIM['BUDGET_S'] - (time.time() - t0)
        _t = globals().get('NB_T0')
        if isinstance(_t, (int, float)):
            left = min(left, 8.75 * 3600 - (time.time() - float(_t)) - 300.0)
        if left < 120.0:
            return 0, 'budget exhausted'
        gl = gl_fuse.run_gl(pkg, items, workdir=_GLSIM['WORK'], device=dev, budget_s=left, site=site,
                            grace_s=60.0, log=print, extra_args=tuple(_GLSIM.get('EXTRA_ARGS', ())))
        nch = 0
        for mid in keep:
            d = R[mid]; sc = gl.get(mid) or {}
            n = min(_GLSIM['N'], len(d['smiles']))
            vals = [sc.get(str(s)) for s in d['smiles'][:n]]
            ok = [i for i, v in enumerate(vals) if v is not None and np.isfinite(v)]
            if len(ok) < 2:
                continue
            xs = np.array([float(vals[i]) for i in ok])
            sd = float(xs.std(ddof=1)) if len(xs) > 1 else 0.0
            z = (xs - xs.mean()) / sd if sd > 0 else np.zeros(len(xs))
            s2 = [float(v) for v in d['s'][:n]]
            for k, i in enumerate(ok):
                s2[i] += _GLSIM['W'] * float(z[k])
            order = sorted(range(n), key=lambda i: (-s2[i], i))
            for key in ('smiles', 'keys', 'fz', 'prior', 'pc', 'nb', 'sn'):
                arr = d.get(key)
                if isinstance(arr, list) and len(arr) >= n:
                    arr[:n] = [arr[i] for i in order]
            d['s'][:n] = [s2[i] for i in order]
            nch += 1
        shutil.rmtree(_GLSIM['WORK'], ignore_errors=True)
        return nch, 'ok'
    try:
        _n_gl, _st = _vt_glsim(R, test)
        print(f'[vt] glsim: {_n_gl}/{len(R)} molecules re-scored ({_st}); {_GLSIM}', flush=True)
    except Exception:
        traceback.print_exc()
        print('[vt] glsim failed (fail closed): channel records unchanged', flush=True)
'''

NEW = OLD + INSERT
P_GLSIM = [(OLD, NEW)]

DRY_MARK = "    # ===== glsim: GLACIER forward-simulated cosine term"
CALL_MARK = "    try:\n        _n_gl, _st = _vt_glsim(R, test)"


def block_source(new_src):
    a = new_src.index(DRY_MARK)
    b = new_src.index(CALL_MARK)
    return new_src[a:b]


def main():
    verdict = "NOT READY"
    rep = {}
    nb = json.load(open(NB_PATH, encoding="utf-8"))
    whole = "\n@@CELL@@\n".join("".join(c.get("source", [])) for c in nb["cells"])
    vt_cells = [i for i, c in enumerate(nb["cells"])
                if "# ===== VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", []))]
    print(f"notebook cells {len(nb['cells'])} | VT cell(s) {vt_cells}")
    assert len(vt_cells) == 1, vt_cells
    ci = vt_cells[0]
    counts = {}
    for k, (old, new) in enumerate(P_GLSIM):
        c_all = whole.count(old)
        c_cell = "".join(nb["cells"][ci]["source"]).count(old)
        counts[f"old{k}"] = {"notebook": c_all, "vt_cell": c_cell}
        print(f"P_GLSIM[{k}]: occurrences in notebook {c_all} (VT cell {c_cell})")
        assert c_all == 1 and c_cell == 1, f"old{k} not unique: notebook {c_all}, cell {c_cell}"
    src = "".join(nb["cells"][ci]["source"])
    for old, new in P_GLSIM:
        src = src.replace(old, new)
    nb2 = json.loads(json.dumps(nb))
    nb2["cells"][ci]["source"] = src.splitlines(keepends=True)
    for i, c in enumerate(nb2["cells"]):
        s = "".join(c.get("source", []))
        try:
            if c["cell_type"] == "code":
                compile(s, f"cell{i}", "exec")
        except SyntaxError as e:
            print(f"cell {i} FAILED to compile: {e}")
            raise
    print(f"all {len(nb2['cells'])} cells compile (patched cell {ci} included)")

    # ---------------- local dry run on 3 molecules ----------------
    ns = dict(os=os, sys=sys, json=json, glob=glob, time=time, traceback=traceback,
              shutil=shutil, np=__import__("numpy"), pd=__import__("pandas"))
    block = block_source(src)
    assert "def _vt_glsim" in block
    exec(compile("\n".join(l[4:] if l.startswith("    ") else l for l in block.splitlines()),
                 "<glsim_block>", "exec"), ns)
    ns["_GLSIM"].update(SITE="none", DEVICE="cpu", PKG_GLOB=os.path.join(GL_PKG, "gl_runner.py"),
                        WORK=os.path.join(tempfile.gettempdir(), "glsim_dry_work"),
                        EXTRA_ARGS=("--any-rdkit",))   # local RDKit 2026.09 vs the panel's 2025.03: dry run only
    import pandas as pd
    R_all = json.load(open(VT_LISTS, encoding="utf-8"))
    te = pd.read_parquet(TEST_PARQUET)
    pos = te[te.ionization_mode.astype(str).str.lower().str.startswith("pos")]
    picks = []
    for mid, d in R_all.items():
        rows = pos[pos.molecule_id == mid]
        if len(rows) and len(d.get("smiles", [])) >= 5:
            picks.append((mid, d))
        if len(picks) == 3:
            break
    print(f"dry-run molecules: {[m for m, _ in picks]}")
    assert len(picks) == 3, f"only {len(picks)} molecules with positive spectra"
    R3 = {m: json.loads(json.dumps(d)) for m, d in picks}
    before = {m: ([round(x, 3) for x in d["s"][:10]], list(d["smiles"][:5])) for m, d in R3.items()}
    t0 = time.time()
    n, st = ns["_vt_glsim"](R3, TEST_PARQUET)
    dry = dict(status=st, n=n, seconds=round(time.time() - t0, 1), molecules=[])
    for m, d in R3.items():
        b_s, b_top = before[m]
        dry["molecules"].append(dict(
            mid=m, s_before=b_s, s_after=[round(x, 3) for x in d["s"][:10]],
            top5_before=b_top, top5_after=list(d["smiles"][:5]),
            changed=bool(d["smiles"][:5] != b_top)))
        print(f"{m}: status {st} | top5 before {b_top}")
        print(f"{' ' * len(m)}  top5 after  {list(d['smiles'][:5])}")
        print(f"{' ' * len(m)}  s[:10] before {b_s}")
        print(f"{' ' * len(m)}  s[:10] after  {[round(x, 3) for x in d['s'][:10]]}")
    ok_dry = st == "ok" and n == 3 and all(
        len(d["s"][:10]) == 10 for d in R3.values())
    rep["counts"] = counts
    rep["cells_compile"] = True
    rep["dry_run"] = dry
    json.dump(rep, open(os.path.join(OUT_DIR, "glsim_dryrun.json"), "w"), indent=1)
    verdict = "READY" if ok_dry else "NOT READY"
    print(f"\nVERDICT: {verdict}")
    return verdict, rep


if __name__ == "__main__":
    v, rep = main()
    json.dump(dict(verdict=v, **rep),
              open(os.path.join(OUT_DIR, "glsim_patch_verify.json"), "w"), indent=1)
