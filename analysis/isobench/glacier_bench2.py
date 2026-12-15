"""GLACIER variants on the isomer bench (CPU), next to glacier_bench.py (stock + ft2, [M+H]+, mean CE):
  --mode each : stock + ft2 on [M+H]+, a merged-CE spectrum ([20, 40, 60, 80]) matched to the merge of one prediction per
                listed CE (the stock runner predicts once at the mean CE) -> glacier_each_stock / _ft2 / glacier_each
  --mode all  : ft2 ('Unknown' slot) on ALL spectra of the 10 test adducts (model adduct names), mean over spectra
                -> glacier_ft2_all, and glacier_mix = mean(stock [M+H]+, ft2 all adducts)

python analysis/isobench/glacier_bench2.py --mode each|all   (run with work/fiora_venv python)
"""
import argparse
import importlib.util
import json

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
spec = importlib.util.spec_from_file_location('panel_glacier', f'{ROOT}/analysis/fiora/panel_glacier.py')
PG = importlib.util.module_from_spec(spec); spec.loader.exec_module(PG)
GR, torch = PG.GR, PG.torch
GL_AD_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+NH4]+', '[M+K]+': '[M+K]+',
             '[M-H2O+H]+': '[M-H2O+H]+', '[M-2H2O+H]+': '[M+H-2H2O]+', '[M-H]-': '[M-H]-',
             '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Cl]-': '[M+Cl]-', '[M-H2O-H]-': '[M-H2O-H]-'}


def plan_each(spectra, instr):
    out = []
    for sp in spectra:
        if sp['adduct'] != '[M+H]+':
            continue
        qm, qp = GR.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ces = tuple(sorted({GR.ce_bucket(float(c)) for c in (sp.get('ce_ev') or [])}))
        if len(ces) > 1:
            ce = ces
        else:
            ce = GR.ce_bucket(GR.spectrum_ce(sp))
            if not np.isfinite(ce):
                ce = tuple(GR.SUM_CE)
        out.append((qm, qp, '[M+H]+', instr, ce))
    return out


def plan_all(spectra, instr):
    out = []
    for sp in spectra:
        ad = GL_AD_MAP.get(sp['adduct'])
        if ad is None:
            continue
        qm, qp = GR.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ce = GR.ce_bucket(GR.spectrum_ce(sp))
        if not np.isfinite(ce):
            ce = tuple(GR.SUM_CE)
        out.append((qm, qp, ad, instr, ce))
    return out


def score(model, instr, bench, plan_fn):
    PG.plan_of = plan_fn                      # score_panel looks plan_of up in its own module at call time
    return PG.score_panel(model, instr, bench)


def mean_of(bench, parts):
    out = {}
    for m in bench:
        d = {}
        for s in {c['smiles'] for c in m['cands']}:
            v = [p.get(m['mid'], {}).get(s) for p in parts]
            v = [x for x in v if x is not None]
            if v:
                d[s] = float(np.mean(v))
        out[m['mid']] = d
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True, choices=['each', 'all'])
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    torch.set_num_threads(4)                  # two modes run side by side
    bench = json.load(open(f'{ROOT}/work/isobench/bench.json'))
    if a.limit:
        bench = bench[:a.limit]
    out = {}
    if a.mode == 'each':
        for tag, (ck, instr) in PG.CKPTS.items():
            out[f'glacier_each_{tag}'] = score(PG.load(ck), instr, bench, plan_each)
            PG.log('each', tag, 'molecules scored', sum(bool(v) for v in out[f'glacier_each_{tag}'].values()))
        out['glacier_each'] = mean_of(bench, [out['glacier_each_stock'], out['glacier_each_ft2']])
    else:
        ck, instr = PG.CKPTS['ft2']
        out['glacier_ft2_all'] = score(PG.load(ck), instr, bench, plan_all)
        PG.log('all ft2 molecules scored', sum(bool(v) for v in out['glacier_ft2_all'].values()))
        base = json.load(open(f'{ROOT}/work/isobench/scores_glacier.json'))
        out['glacier_mix'] = mean_of(bench, [base['glacier_stock'], out['glacier_ft2_all']])
    name = f'scores_glacier_{a.mode}.json' if not a.limit else f'test_glacier_{a.mode}.json'
    json.dump(out, open(f'{ROOT}/work/isobench/{name}', 'w'))
    PG.log('done', a.mode)


if __name__ == '__main__':
    main()
