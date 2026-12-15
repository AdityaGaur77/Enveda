"""GLACIER per-candidate scores on the 248-molecule panel (CPU), for the FIORA comparison: stock checkpoint (QTOF token)
and fine-tune v2 best.pt ('Unknown' token), [M+H]+ spectra, mean CE = the config R pipeline setting. Scoring code as in
kaggle/glacier_ft/glacier_ft.py (plan_of / score_of / run_scoring).

python analysis/fiora/panel_glacier.py [--limit N]  -> work/fiora/panel_glacier.json ({tag: {mid: {smiles: score}}})
"""
import argparse
import json
import os
import sys
import tempfile
import time
import types

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
GL_PKG = f'{ROOT}/ext/ahmedberatozer__casmi26-glacier'
CKPTS = {'stock': (f'{GL_PKG}/ckpt/glacier.pt', 'QTOF'),
         'ft2': (f'{ROOT}/work/out_glacier_ft2_v1/ft_out/best.pt', 'Unknown')}
OUT = f'{ROOT}/work/fiora/panel_glacier.json'
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


sys.path.insert(0, GL_PKG)
import gl_runner as GR  # noqa: E402

GR.setup_env(types.SimpleNamespace(pkg=GL_PKG, site='none', wheels=None, any_rdkit=True), log)
import torch  # noqa: E402
import ms_pred.common.chem_utils as cu  # noqa: E402

cu.user_cache_dir = lambda name, *x, **k: os.path.join(tempfile.gettempdir(), 'ice_ms_pred_cache', name)
from ms_pred.glacier import joint_model as GJM  # noqa: E402
from rdkit import RDLogger  # noqa: E402

RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def load(ckpt):
    c = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = c['state_dict']
    hp = {k: v for k, v in dict(c['hyper_parameters']).items() if not str(k).startswith('_')}
    GR._align_onehot_tables(sd)
    m = GJM.JointModel(**hp)
    m.load_state_dict(sd, strict=True)
    m._predict_prepared = True
    return m.eval()


def plan_of(spectra, instr):
    out = []
    for sp in spectra:
        if sp['adduct'] != '[M+H]+':
            continue
        qm, qp = GR.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ce = GR.ce_bucket(GR.spectrum_ce(sp))
        if not np.isfinite(ce):
            ce = tuple(GR.SUM_CE)
        out.append((qm, qp, '[M+H]+', instr, ce))
    return out


def score_panel(model, instr, panel):
    P = GR.Predictor(model, 'cpu', 32, lambda *a: None)
    ents, J = [], set()
    for m in panel:
        plan = plan_of(m['spectra'], instr)
        cands = [c['smiles'] for c in m['cands'] if GR.smiles_ok(c['smiles'])[0]]
        ents.append((m['mid'], plan, cands))
        for _, _, ad, ins, ce in plan:
            for c in cands:
                for e in (ce if isinstance(ce, tuple) else (ce,)):
                    J.add((c, ad, ins, float(e)))
    log(instr, 'jobs', len(J))
    with torch.no_grad():
        P.predict(J, float('inf'))
    res = {}
    for mid, plan, cands in ents:
        sc = {}
        for c in cands:
            sims = []
            for qm, qp, ad, ins, ce in plan:
                if isinstance(ce, tuple):
                    parts = [P.cache.get((c, ad, ins, float(e))) for e in ce]
                    parts = [p for p in parts if p is not None]
                    pr = GR.merge(parts) if len(parts) == len(ce) else None
                else:
                    pr = P.cache.get((c, ad, ins, float(ce)))
                if pr is None:
                    continue
                pm, pp = GR.prep_query(pr[0], pr[1], GR.FLOOR, GR.TOPK, GR.POWER, GR.ENTW)
                s = GR.entropy_sim(qm, qp, pm, pp, GR.TOL, GR.PPM)
                if np.isfinite(s):
                    sims.append(s)
            if sims:
                sc[c] = float(np.mean(sims))
        res[mid] = sc
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ckpt', action='append', default=[], help='tag=path|instr (repeatable; default: stock and ft2)')
    ap.add_argument('--out', default=OUT); a = ap.parse_args()
    ckpts = {c.split('=', 1)[0]: tuple(c.split('=', 1)[1].split('|')) for c in a.ckpt} or CKPTS
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    if a.limit:
        panel = panel[:a.limit]
    out = {}
    for tag, (ck, instr) in ckpts.items():
        out[tag] = score_panel(load(ck), instr, panel)
        log(tag, 'molecules scored', sum(bool(v) for v in out[tag].values()))
        json.dump(out, open(a.out if not a.limit else a.out.replace('.json', '_test.json'), 'w'))
    log('done')


if __name__ == '__main__':
    main()
