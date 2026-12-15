"""FIORA (BAMeScience/fiora, open model OS v1.0.0, MSnLib v7) on the 248-molecule timsTOF panel, same protocol as the
GLACIER panel eval (kaggle/glacier_ft/glacier_ft.py panel_eval): candidates = top-30 same-formula PubChem by FPNet A+B,
score = mean entropy similarity (gl_runner settings) over the molecule's spectra, MRR with pessimistic ties, fused
z(FP) + l z(FIORA). FIORA covers [M+H]+ and [M-H]- only.

Reference (stock GLACIER, [M+H]+ only, 195 molecules): alone 0.601, fused l = 0.5 / 1 / 2: 0.502 / 0.529 / 0.559.

work/fiora_venv/Scripts/python analysis/fiora/panel_fiora.py [--limit N]
-> work/fiora/panel_scores.json ({mid: {smiles: {adduct: score}}}) and the printed metrics.
"""
import argparse
import ast
import importlib.resources as resources
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
from rdkit import RDLogger  # noqa: E402

RDLogger.DisableLog('rdApp.*')

ROOT = r'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/fiora'
ADDUCTS = ('[M+H]+', '[M-H]-')
FLOOR, TOPK, POWER, ENTW, TOL, PPM = 0.002, 256, 1.0, True, 0.01, 20.0   # gl_runner settings
LAMS = (0.5, 1.0, 2.0)
CE_MODE = os.environ.get('FIORA_CE', 'ev')        # 'ev' (as measured) | 'nce' (converted) | 'fixed<N>'


# ---------------------------------------------------------------- entropy similarity (gl_runner, without numba)
def _weights(it):
    p = np.asarray(it, float) ** POWER
    p = p / p.sum()
    S = -(p[p > 0] * np.log(p[p > 0])).sum()
    if ENTW and S < 3.0:
        p = p ** (0.25 + 0.25 * S)
        p = p / p.sum()
    return p


def prep(mz, it):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    if not len(it) or it.max() <= 0:
        return np.zeros(0), np.zeros(0)
    k = it >= FLOOR * it.max()
    mz, it = mz[k], it[k]
    if len(it) > TOPK:
        o = np.sort(np.argsort(it)[-TOPK:]); mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o], _weights(it[o])


def entropy_sim(qm, qp, cm, cp):
    if not len(qm) or not len(cm):
        return 0.0
    ent = lambda v: -(v[v > 0] * np.log(v[v > 0])).sum()  # noqa: E731
    SA, SB = ent(qp), ent(cp)
    i = j = 0; vals = []
    while i < len(qm) and j < len(cm):
        t = max(TOL, qm[i] * PPM * 1e-6); d = qm[i] - cm[j]
        if d < -t:
            vals.append(qp[i] * 0.5); i += 1
        elif d > t:
            vals.append(cp[j] * 0.5); j += 1
        else:
            vals.append((qp[i] + cp[j]) * 0.5); i += 1; j += 1
    vals += list(qp[i:] * 0.5) + list(cp[j:] * 0.5)
    s = 1.0 - (2.0 * ent(np.asarray(vals)) - SA - SB) / np.log(4.0)
    return max(0.0, float(s))


def _z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    z = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    z[~ok] = 0.0
    return z


def rr_of(s, ti):
    s = np.asarray(s, float); t = s[ti]
    return 1.0 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


# ---------------------------------------------------------------- FIORA
def load_model():
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MS.SimulationFramework import SimulationFramework
    with resources.as_file(resources.files('fiora.resources.models').joinpath('fiora_OS_v1.0.0.pt')) as p:
        model = FioraModel.load_from_state_dict(str(p))
    model.eval()
    return model, SimulationFramework(None, dev='cpu')


def predict(model, sim, jobs):
    """jobs: list of (smiles, adduct, ce) -> {job: (mz, it)} (None when FIORA cannot build the molecule)."""
    from fiora.cli.predict import build_metabolites
    df = pd.DataFrame([dict(Name=str(i), SMILES=s, Precursor_type=a, CE=float(c), Instrument_type='HCD')
                       for i, (s, a, c) in enumerate(jobs)])
    df, _bad = build_metabolites(df, model.model_params)
    out = {j: None for j in jobs}
    for i, r in df.iterrows():
        try:
            st = sim.simulate_and_score(r['Metabolite'], model, 'compiled_probsALL', query_peaks=None, min_intensity=0.001)
            pk = st['sim_peaks']
            out[jobs[int(r['Name'])]] = (np.asarray(pk['mz'], float), np.asarray(pk['intensity'], float))
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    if a.limit:
        panel = panel[:a.limit]
    t0 = time.time()
    model, sim = load_model()
    plans, jobs = {}, set()
    for m in panel:
        cands = [c['smiles'] for c in _lit(m['cands'])]
        plan = []
        for sp in _lit(m['spectra']):
            if sp['adduct'] not in ADDUCTS:
                continue
            ce = _lit(sp.get('ce_ev'))
            ce = float(np.mean(ce)) if ce else 30.0
            if CE_MODE == 'nce':                         # eV -> NCE (Orbitrap HCD: eV = NCE * m/z / 500)
                ce = ce * 500.0 / float(sp['prec'])
            elif CE_MODE.startswith('fixed'):
                ce = float(CE_MODE[5:])
            ce = float(min(100.0, round(ce)))
            mz, it = np.asarray(_lit(sp['mz']), float), np.asarray(_lit(sp['it']), float)
            prec = float(sp['prec']); k = mz <= prec + 0.5
            qm, qp = prep(mz[k], it[k])
            if len(qm):
                plan.append((sp['adduct'], ce, qm, qp))
                jobs |= {(c, sp['adduct'], ce) for c in cands}
        plans[m['mid']] = plan
    jobs = sorted(jobs)
    print('molecules', len(panel), '| FIORA jobs', len(jobs), flush=True)
    pred = {}
    B = 500
    for b in range(0, len(jobs), B):
        pred.update(predict(model, sim, jobs[b:b + B]))
        print(f'  predicted {min(b + B, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    n_fail = sum(v is None for v in pred.values())
    scores = {}
    for m in panel:
        sc = {}
        for c in [c['smiles'] for c in _lit(m['cands'])]:
            per = {}
            for ad, ce, qm, qp in plans[m['mid']]:
                p = pred.get((c, ad, ce))
                if p is None:
                    continue
                cm, cp = prep(*p)
                per.setdefault(ad, []).append(entropy_sim(qm, qp, cm, cp))
            sc[c] = {ad: float(np.mean(v)) for ad, v in per.items()}
        scores[m['mid']] = sc
    json.dump(scores, open(f'{OUT}/panel_scores{"" if CE_MODE == "ev" and not a.limit else "_" + CE_MODE + str(a.limit or "")}.json', 'w'))
    print('FIORA failures', n_fail, 'of', len(pred), f'| {time.time() - t0:.0f}s')

    def report(tag, which):
        alone, fused, n = [], {l: [] for l in LAMS}, 0
        for m in panel:
            cs = _lit(m['cands'])
            if len(cs) < 2:
                continue
            ti = [i for i, c in enumerate(cs) if c['truth']][0]
            g = []
            for c in cs:
                d = scores[m['mid']].get(c['smiles'], {})
                v = [d[x] for x in which if x in d]
                g.append(float(np.mean(v)) if v else np.nan)
            g = np.asarray(g)
            if not np.isfinite(g[ti]):
                continue
            n += 1
            alone.append(rr_of(np.where(np.isfinite(g), g, -1.0), ti))
            fp = np.array([c['fp'] for c in cs], float)
            for l in LAMS:
                fused[l].append(rr_of(_z(fp) + l * _z(g), ti))
        fz = {l: round(float(np.mean(v)), 4) for l, v in fused.items()}
        print(f'{tag}: covered {n} | FIORA alone MRR {np.mean(alone):.4f} top1 {np.mean([x == 1 for x in alone]):.3f}'
              f' | fused z(FP)+l z(FIORA) {fz}')

    report('[M+H]+ spectra only', ('[M+H]+',))
    report('[M-H]- spectra only', ('[M-H]-',))
    report('[M+H]+ and [M-H]-', ADDUCTS)


if __name__ == '__main__':
    main()
