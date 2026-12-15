# patch_vt2.py — VT2: two-step virtual derivatives when the one-step VT window is thin.
#
# Target: cell 53 (header '# ===== VIRTUAL NATURAL-PRODUCT TIER') of
# kaggle/a511-nist/casmi26-a511-nist.ipynb, built by kaggle/p500/make_variant.py:
#     py kaggle/p500/make_variant.py vt2 a511-nist
# (make_variant's `here` is kaggle/<base>, so the base is a511-nist, the scored 0.511 notebook;
#  kaggle/p500/casmi26-p500.ipynb has no VT cell at all.)
#
# Why not edit the base64 blob: the VT scoring loop (`window`, `score_one`, `merge`) lives inside
# `_VT_FILES['vt_core.py']`, which make_variant.py decodes itself. A patch pair therefore cannot be a
# one-line str.replace inside that logic. Instead the cell APPENDS a self-contained extension to the
# decoded vt_core.py just before `import vt_core`, and the extension rebinds `init_worker` and
# `score_one` inside the module. vt_runner, vt_core.merge, VT_RULE and the base64 payload stay
# byte-identical.
#
#   P_VT2[0] — append VT2_SRC to the decoded vt_core.py.  On a thin one-step window it adds two-step
#              products, scores them with the same f.z / window mean / window sd / K cut, and lets the
#              unchanged merge decide.  CPU only: RDKit reaction SMARTS + numpy, no torch, no CUDA.
#   P_VT2[1] — one aggregate log line after the overlay:
#              `[vt2] molecules=<n> rows=<n> seconds=<s>`
#
# Run: python -I -X utf8 analysis/deepseek/patch_vt2.py

import ast
import json

NB_PATH = 'kaggle/a511-nist/casmi26-a511-nist.ipynb'
OUT_PATH = 'analysis/deepseek/work/patch_vt2_check.ipynb'

# ─────────────────────────────────────────────────────────────────────────────────────────────────
# Appended to the decoded vt_core.py. Plain ASCII, no triple quotes, no backslash at end of a line.
VT2_SRC = r'''
# ===== vt2: two-step virtual derivatives for a THIN one-step window =====
# Gate.  VT0 converts the window rows into at most K=50 kept structures, i.e. ~56 rows per kept
# structure at the measured median window (2,786 rows).  The measured spread over the class-3 tail is
# 525 .. 10,293 rows (13 panel molecules) and 2,786 median / 7,040 max on the 12-molecule commit run:
# the window is NEVER empty, so "no row in the ppm window" cannot fire, and N is the whole gate.
# VT2_MIN=4000 fires on 8/13 = 62 % of the measured tail windows.  Cost is what sets it: an always-on
# VT2 costs ~35 s generation + ~25 s extra fingerprinting per molecule, 400 molecules / 4 workers =
# ~1.7 h, which does not fit the runner's BUDGET_S=6000 s.  At 62 % it is ~1.2 h, and the 38 % it
# leaves out are exactly the molecules whose one-step tier already holds >4,000 rows (~70 own-key
# structures before the K=50 cut) - the ones with the least room for a second transform step.
# Products.  The pool is indexed by exact mass.  For every exact transform-pair delta (ascending
# |delta|, so the cheap zero-delta isomerisations are never starved by the deadline) the pool
# structures at mass ~= target - delta are the possible parents; each is pushed through the pair with
# the SAME table VT0 was built from (casmi.derive._TRANSFORMS) and kept only if its real mass lands in
# the unchanged ppm window.  Cap: VT2_MAX_ROWS rows and VT2_MAX_S seconds per molecule.
# Scoring.  Same f.z, same window mean/sd, same K cut, same merge.  A generated row carries prior 0
# (no W_TF/W_NP/W_LP evidence - it has no measured route), pc 0, nb 0.
# Fail closed.  Any exception returns the untouched one-step record.
VT2_MIN = 4000
VT2_MAX_ROWS = 20000
VT2_MAX_S = 60.0
VT2_MAX_PAR = 64
VT2_MAX_REACT = 100000
VT2_TOL = 0.003
VT2_MAX_PROD = 24

_vt2_grp = None
_vt2_pre = None


def _vt2_groups():
    global _vt2_grp
    if _vt2_grp is None:
        from casmi import derive as _d
        by = {}
        for combo, m in _d._combos(2):
            if len(combo) == 2:
                by.setdefault(round(float(m), 5), []).append(combo)
        _vt2_grp = sorted(by.items(), key=lambda kv: (abs(kv[0]), len(kv[1]), kv[0]))
    return _vt2_grp


def _vt2_tdelta():
    from casmi import derive as _d
    return {n: _d._delta_mass(v[1]) for n, v in _d._TRANSFORMS.items()}


def _vt2_window(target, c):
    return target / (1.0 + c['ERR_HI'] * 1e-6), target / (1.0 + c['ERR_LO'] * 1e-6)


def _vt2_parents(target, c):
    mass = _W.get('pv_mass'); smi = _W.get('pv_smi')
    if mass is None or smi is None:
        raise RuntimeError('vt2 pool index missing')
    lo, hi = _vt2_window(target, c)
    out, seen = [], set()
    for d, _c in _vt2_groups():
        a = int(np.searchsorted(mass, lo - d - 0.002, 'left'))
        b = int(np.searchsorted(mass, hi - d + 0.002, 'right'))
        if b <= a:
            continue
        if b - a > VT2_MAX_PAR:
            k = (a + b) // 2
            a = max(a, k - VT2_MAX_PAR // 2)
            b = min(b, a + VT2_MAX_PAR)
        for i in range(a, b):
            s = smi[i]
            if isinstance(s, str) and s and s not in seen:
                seen.add(s)
                out.append((float(mass[i]), s))
    return out


def _vt2_products(target, c, deadline):
    from casmi import derive as _d
    from rdkit import Chem
    chem = _W['chem']
    lo, hi = _vt2_window(target, c)
    tol = max(VT2_TOL, target * 1.0e-5)
    td = _vt2_tdelta()
    rows, seen, nr = [], set(), [0]

    def _stop():
        return len(rows) >= VT2_MAX_ROWS or nr[0] >= VT2_MAX_REACT or time.time() > deadline

    for m0, s0 in _vt2_parents(target, c):
        if _stop():
            break
        mol0 = Chem.MolFromSmiles(s0)
        if mol0 is None:
            continue
        try:
            combos = _d.matching_transforms(target - m0, tol, 2)
        except Exception:
            continue
        combos.sort(key=lambda cmb: (abs(sum(td.get(n, 0.0) for n in cmb)), cmb))
        for combo in combos:
            if _stop():
                break
            mols = [mol0]
            for name in combo:
                nxt = []
                for m in mols[:VT2_MAX_PROD]:
                    if _stop():
                        break
                    try:
                        nxt.extend(_d.apply_transform(m, name, max_products=VT2_MAX_PROD))
                    except Exception:
                        pass
                    nr[0] += 1
                    if nr[0] >= VT2_MAX_REACT:
                        break
                mols = nxt
                if not mols or _stop():
                    break
            for m in mols:
                if _stop():
                    break
                try:
                    s = Chem.MolToSmiles(m)
                except Exception:
                    continue
                if not s or s in seen:
                    continue
                seen.add(s)
                mp = chem.mol_props(s)
                if mp is None or not (lo - 1e-6 <= mp[1] <= hi + 1e-6):
                    continue
                rows.append(s)
    return rows


_vt2_init0 = init_worker


def init_worker(*args, **kwargs):
    _vt2_init0(*args, **kwargs)
    try:
        import pandas as _pd
        path = args[2] if len(args) > 2 else kwargs.get('pool_meta_path')
        pm = _pd.read_parquet(path, columns=['mass', 'smiles'])
        m = pm.mass.values.astype(np.float64); s = pm.smiles.values
        o = np.argsort(m, kind='stable')
        _W['pv_mass'] = m[o]; _W['pv_smi'] = s[o]
        del pm, m, s
    except Exception as e:
        print('[vt2] pool index failed', repr(e), flush=True)
        _W.pop('pv_mass', None); _W.pop('pv_smi', None)


_vt2_score0 = score_one


def score_one(task):
    mid, d = _vt2_score0(task)
    if not isinstance(d, dict) or int(d.get('n_window') or 0) >= VT2_MIN:
        return mid, d
    try:
        t0 = time.time()
        c = _W['cfg']; chem = _W['chem']; bits = _W['bits']
        z = np.asarray(task[2], np.float32)
        prods = _vt2_products(float(task[1]), c, t0 + VT2_MAX_S)
        mu = float(d.get('fz_mean') or 0.0); sd = float(d.get('fz_sd') or 1.0) or 1.0
        kmax = int(c.get('K') or 50)
        nb = dict(zip(d.get('smiles') or [], d.get('nb') or []))
        cand = []
        for smi in prods:
            fp = chem.raw_fingerprint(smi)
            if fp is None:
                continue
            cand.append(((float(fp[bits].astype(np.float32) @ z) - mu) / sd, smi, 0.0, 0, 0.0))
        for s, smi, f, p, k in zip(d.get('s') or [], d.get('smiles') or [], d.get('fz') or [],
                                   d.get('prior') or [], d.get('pc') or []):
            cand.append((float(s), smi, float(f), float(p), int(k)))
        cand.sort(key=lambda x: -x[0])
        keep, seen = [], set()
        for s, smi, fz, pr, pc in cand:
            if len(keep) >= kmax:
                break
            k = chem.score_key(smi)
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                continue
            keep.append((s, smi, fz, pr, pc, k))
        pset = set(prods)
        d['vt2_rows'] = len(prods); d['vt2_secs'] = time.time() - t0
        if not any(x[1] in pset for x in keep):
            return mid, d
        d['smiles'] = [x[1] for x in keep]; d['keys'] = [x[5] for x in keep]
        d['fz'] = [x[2] for x in keep]; d['prior'] = [x[3] for x in keep]
        d['s'] = [x[0] for x in keep]; d['pc'] = [x[4] for x in keep]
        d['nb'] = [float(nb.get(x[1], 0.0)) for x in keep]
        if 'nfp' in d:  # vt2: rerank fingerprints must match the NEW list
            d.pop('nfp', None); d.pop('nfp_ok', None)
            nf = int(c.get('NFP', 0))
            if nf and d['smiles']:
                import vt_kit_features as kf
                fps = np.zeros((min(nf, len(d['smiles'])), 2048), np.uint8); okf = []
                for i, smi in enumerate(d['smiles'][:nf]):
                    try:
                        fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
                    except Exception:
                        okf.append(0)
                d['nfp'] = np.packbits(fps, axis=1); d['nfp_ok'] = okf
        return mid, d
    except Exception as e:
        print('[vt2] failed', task[0], repr(e), flush=True)
        return mid, d
'''

# ── Pair 1: write the decoded VT files, then append the extension to vt_core.py.
_O1 = ("    for name, b64 in _VT_FILES.items():\n"
       "        open(os.path.join(vdir, name), 'wb').write(base64.b64decode(b64))\n")
_N1 = (_O1
       + "    _vt2_src = " + repr(VT2_SRC) + "   # vt2: two-step extension, appended before `import vt_core`\n"
       + "    with open(os.path.join(vdir, 'vt_core.py'), 'a', encoding='utf-8') as _vt2f:\n"
       + "        _vt2f.write(_vt2_src)\n")

# ── Pair 2: exactly one aggregate log line for the overlay.
_O2 = "    nw = np.array([d['n_window'] for d in R.values()]); f = np.array(firsts)\n"
_N2 = (_O2
       + "    _v2 = [(int(d.get('vt2_rows', 0)), float(d.get('vt2_secs', 0.0))) if isinstance(d, dict) else (0, 0.0) for d in R.values()]\n"
       + "    print(f'[vt2] molecules={sum(1 for _r, _s in _v2 if _r)} "
         "rows={sum(_r for _r, _s in _v2)} seconds={sum(_s for _r, _s in _v2):.1f}', flush=True)\n")

P_VT2 = [(_O1, _N1), (_O2, _N2)]


def joined_source(cell):
    src = cell.get('source', '')
    return src if isinstance(src, str) else ''.join(src)


def main():
    with open(NB_PATH, encoding='utf-8') as f:
        nb = json.load(f)
    nb2 = json.loads(json.dumps(nb))
    cells, cells2 = nb['cells'], nb2['cells']
    code_ids = [i for i, c in enumerate(cells) if c.get('cell_type') == 'code']
    orig = {i: joined_source(cells[i]) for i in code_ids}

    plan, report = [], []
    for old, new in P_VT2:
        hits = [(i, orig[i].count(old)) for i in code_ids if old in orig[i]]
        total = sum(n for _, n in hits)
        print(f'  count(old) = {total} in cells {[i for i, _ in hits]}'
              f' | count(old, unique cell) = {hits[0][1] if len(hits) == 1 else "n/a"}')
        if total != 1:
            report.append((False, f'old count={total} (cells {hits})'))
        else:
            plan.append((old, new, hits[0][0]))
            report.append((None, hits[0][0]))

    patched = {}
    for old, new, ci in plan:
        text = joined_source(cells2[ci])
        assert old in text
        text = text.replace(old, new)
        # new extends old, so old must survive exactly as many times as new appears
        assert text.count(new) == 1 and text.count(old) == 1, (text.count(new), text.count(old))
        cells2[ci]['source'] = text
        patched[ci] = text

    ok_all = True
    for (old, new), (status, info) in zip(P_VT2, report):
        if status is None:
            try:
                ast.parse(patched[info])
                ok, msg = True, f'cell {info}, replaced 1x, ast.parse OK'
            except SyntaxError as e:
                ok, msg = False, f'SyntaxError: {e}'
        else:
            ok, msg = False, info
        ok_all &= ok
        print(f'[{"OK" if ok else "FAIL"}] old[{len(old)} chars, starts {old.strip()[:40]!r}]: {msg}')

    try:
        compile(VT2_SRC, 'vt2_src', 'exec')
        print(f'[OK] VT2_SRC compiles ({len(VT2_SRC)} chars, {VT2_SRC.count(chr(10))} lines)')
        bad = [w for w in ('torch', 'cuda', 'device', 'half') if w in VT2_SRC]
        print(f'[OK] CPU only: no torch/cuda reference in VT2_SRC' if not bad else f'[FAIL] device words {bad}')
        ok_all &= not bad
    except SyntaxError as e:
        ok_all = False
        print(f'[FAIL] VT2_SRC does not compile: {e}')

    touched = sorted(patched)
    assert all(joined_source(cells2[i]) == orig[i] for i in code_ids if i not in patched)
    print(f'patched cells: {touched}; untouched cells byte-identical: True')
    print(f'wrote {OUT_PATH}: {"OK" if ok_all else "NOT written (FAIL)"}')
    if ok_all:
        with open(OUT_PATH, 'w', encoding='utf-8', newline='') as f:
            json.dump(nb2, f, ensure_ascii=False)
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
