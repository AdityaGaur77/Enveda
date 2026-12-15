# v56: GLACIER runner wrapper. The casmi26-glacier dataset is read-only, so options the stock gl_runner.py lacks go in
# a small wrapper package in /kaggle/working: ckpt/, src/, shim/ are symlinks to the dataset; gl_runner.py imports the
# stock runner, patches it and runs its main(). ce_mode 'each': a merged-CE spectrum ([20, 40, 60, 80] eV) is matched to
# the sum of one prediction per listed CE (the stock runner predicts once at the mean CE). adducts: list of model adduct
# names GLACIER may score in either ion mode (stock: positive [M+H]+ / [M+Na]+ only).
GL_AD_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+NH4]+', '[M+K]+': '[M+K]+',
             '[M-H2O+H]+': '[M-H2O+H]+', '[M-2H2O+H]+': '[M+H-2H2O]+', '[M-H]-': '[M-H]-',
             '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Cl]-': '[M+Cl]-', '[M-H2O-H]-': '[M-H2O-H]-'}
GL_WRAP_SRC = r'''
import sys, os, json, importlib.util
import numpy as np
OPT = json.loads(%r)
_spec = importlib.util.spec_from_file_location('gl_runner_stock', %r)
GR = importlib.util.module_from_spec(_spec)
sys.modules['gl_runner_stock'] = GR
_spec.loader.exec_module(GR)
if OPT.get('adducts'):
    _OK = set(OPT['adducts'])
    GR.is_covered = lambda sp: sp.get('adduct') in _OK
if OPT.get('instr_any'):                 # v57: any instrument slot of the checkpoint (fine-tune v2: timsTOF = 'Unknown')
    _tok0 = GR.instr_token
    GR.instr_token = lambda sp: sp['instr'] if sp.get('instr') in ('Orbitrap', 'QTOF', 'IT-FT', 'Unknown') else _tok0(sp)


def _ces(sp):
    ce = GR.ce_bucket(GR.spectrum_ce(sp))
    if not np.isfinite(ce):
        return tuple(GR.SUM_CE)
    if OPT.get('ce_mode') == 'each':
        ces = tuple(sorted({GR.ce_bucket(float(c)) for c in (sp.get('ce_ev') or [])}))
        if len(ces) > 1:
            return ces
    return ce


def molecule_plan(mol):
    out = []
    for sp in mol.get('spectra') or []:
        if not GR.is_covered(sp):
            continue
        qm, qp = GR.prep_spectrum(sp)
        out.append((qm, qp, sp['adduct'], GR.instr_token(sp), _ces(sp)))
    return out


def molecule_jobs(plan, cands):
    J = set()
    for _, _, ad, ins, ce in plan:
        for c in cands:
            for e in (ce if isinstance(ce, tuple) else (ce,)):
                J.add((c, ad, ins, float(e)))
    return J


def score_molecule(plan, cands, cache):
    res = {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, ce in plan:
            if isinstance(ce, tuple):
                parts = [cache.get((c, ad, ins, float(e))) for e in ce]
                parts = [p for p in parts if p is not None]
                pr = GR.merge(parts) if len(parts) == len(ce) else None
            else:
                pr = cache.get((c, ad, ins, float(ce)))
            if pr is None:
                continue
            pm, pp = GR.prep_query(pr[0], pr[1], GR.FLOOR, GR.TOPK, GR.POWER, GR.ENTW)
            s = GR.entropy_sim(qm, qp, pm, pp, GR.TOL, GR.PPM)
            if np.isfinite(s):
                sims.append(s)
        res[c] = float(np.mean(sims)) if sims else None
    return res


GR.molecule_plan, GR.molecule_jobs, GR.score_molecule = molecule_plan, molecule_jobs, score_molecule
if __name__ == '__main__':
    sys.exit(GR.main())
'''


def gl_wrap_pkg(gl_pkg, opt, wdir='/kaggle/working/gl_wrap'):
    """-> package dir whose gl_runner.py is the patched stock runner (run_gl takes it in place of the dataset dir)."""
    os.makedirs(wdir, exist_ok=True)
    for d in ('ckpt', 'src', 'shim'):
        dst = os.path.join(wdir, d)
        if not os.path.exists(dst):
            os.symlink(os.path.join(gl_pkg, d), dst, target_is_directory=True)
    with open(os.path.join(wdir, 'gl_runner.py'), 'w') as f:
        f.write(GL_WRAP_SRC % (json.dumps(opt), os.path.join(gl_pkg, 'gl_runner.py')))
    return wdir
