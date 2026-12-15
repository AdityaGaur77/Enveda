"""MS-GPT step 1: the NPLIB1 MIST encoder (MS-GPT release, mist_nplib1.pt) as a fingerprint channel on the panel.

Per panel molecule (248 enveda-np-examples, top-30 same-formula PubChem candidates): every [M+H]+ spectrum gets
peak subformulae of the molecule formula (MIST input), MIST -> 4096-bit Morgan (r2) posterior pi, averaged over the
molecule's spectra. Candidate score = Bernoulli log-likelihood sum z log pi + (1 - z) log(1 - pi) of its Morgan FP.
Reported: MIST alone, and added to the config-R fusion z(FP) + 1.25 z(GLACIER ens) (scores from
work/fiora/panel_glacier.json). Leak check: panel structures that are in the NPLIB1 training split are reported
separately when data/benchmarks/nplib1 is present.

work/fiora_venv/Scripts/python analysis/msgpt/panel_mist.py [--limit N]
needs ext/msgpt/checkpoints/mist/mist_nplib1.pt (SJTU bundle) -> work/msgpt/panel_mist.json
"""
import argparse
import itertools
import json
import os
import re
import sys
import time

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
CKPT = os.environ.get('MS_GPT_MIST_NPLIB1_CKPT', f'{ROOT}/ext/msgpt/checkpoints/mist/mist_nplib1.pt')
OUT = f'{ROOT}/work/msgpt'
PROTON = 1.007276
MONO = {'C': 12.0, 'H': 1.0078250319, 'N': 14.0030740052, 'O': 15.9949146221, 'P': 30.97376151, 'S': 31.97207069,
        'F': 18.99840320, 'Cl': 34.96885271, 'Br': 78.9183376, 'I': 126.904468, 'Si': 27.9769265}
PPM, MIN_TOL, TOPN = 15.0, 0.003, 60


def parse_formula(f):
    d = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def fmt(d):
    order = ['C', 'H'] + sorted(k for k in d if k not in ('C', 'H'))
    return ''.join(f'{e}{d[e] if d[e] != 1 else ""}' for e in order if d.get(e, 0) > 0)


_SUB = {}


def subformulae(formula):
    """All sub-formulae (element counts <= parent, at least one C) -> (sorted neutral masses, formula strings)."""
    if formula in _SUB:
        return _SUB[formula]
    d = parse_formula(formula)
    els = sorted(d)
    masses, names = [], []
    for counts in itertools.product(*[range(d[e] + 1) for e in els]):
        sub = dict(zip(els, counts))
        if sub.get('C', 0) == 0:
            continue
        masses.append(sum(MONO[e] * n for e, n in sub.items()))
        names.append(fmt(sub))
    o = np.argsort(masses)
    _SUB[formula] = (np.asarray(masses)[o], [names[i] for i in o])
    return _SUB[formula]


def annotate(mz, it, formula, prec):
    """Peaks of an [M+H]+ spectrum -> MIST peak_formula dict {formula, formula_mass_no_adduct, inten}."""
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    k = (mz < prec - 0.5) & (it > 0)
    mz, it = mz[k], it[k]
    if len(it) > TOPN:
        o = np.argsort(it)[-TOPN:]; mz, it = mz[o], it[o]
    masses, names = subformulae(formula)
    best = {}
    for m_, i_ in zip(mz, it):
        neutral = m_ - PROTON
        tol = max(MIN_TOL, m_ * PPM * 1e-6)
        a = np.searchsorted(masses, neutral - tol); b = np.searchsorted(masses, neutral + tol)
        if b <= a:
            continue
        j = a + int(np.argmin(np.abs(masses[a:b] - neutral)))
        f = names[j]
        if f not in best or i_ > best[f][1]:
            best[f] = (float(masses[j]), float(i_))
    if not best:
        return None
    fs = list(best)
    inten = np.array([best[f][1] for f in fs]); inten = inten / inten.max()
    return dict(formula=fs, formula_mass_no_adduct=[best[f][0] for f in fs], inten=inten.tolist())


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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    import torch
    _tl = torch.load                                   # checkpoints from a file share: never unpickle code
    torch.load = lambda *a_, **k_: _tl(*a_, **{**k_, 'weights_only': True})
    from ms_gpt.models.mist_nplib1_encoder import NPLIB1MISTEncoder
    t0 = time.time()
    enc = NPLIB1MISTEncoder(checkpoint_path=CKPT, device='cpu')
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    if a.limit:
        panel = panel[:a.limit]
    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    res, n_ann = {}, [0, 0]
    for m in panel:
        items = []
        for sp in m['spectra']:
            if sp['adduct'] != '[M+H]+':
                continue
            n_ann[1] += 1
            pf = annotate(sp['mz'], sp['it'], m['formula'], float(sp['prec']))
            if pf is None:
                continue
            n_ann[0] += 1
            ce = sp.get('ce_ev') or []
            items.append((pf, float(sp['prec']), float(np.mean(ce)) if len(ce) else np.nan))
        if not items:
            continue
        pi = enc.predict_from_raw([x[0] for x in items], [x[1] for x in items], [m['formula']] * len(items),
                                  ['[M+H]+'] * len(items), [x[2] for x in items])
        pi = pi.float().cpu().numpy().mean(0).clip(1e-4, 1 - 1e-4)
        lp, lq = np.log(pi), np.log(1 - pi)
        sc = {}
        for c in m['cands']:
            mol = Chem.MolFromSmiles(c['smiles'])
            if mol is None:
                continue
            z = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), dtype=np.float32)
            sc[c['smiles']] = dict(ll=float(z @ lp + (1 - z) @ lq), cos=float(z @ pi / (np.linalg.norm(z) * np.linalg.norm(pi) + 1e-9)))
        res[m['mid']] = sc
    json.dump(res, open(f'{OUT}/panel_mist.json', 'w'))
    print(f'molecules with MIST scores {len(res)} | [M+H]+ spectra annotated {n_ann[0]}/{n_ann[1]} | {time.time()-t0:.0f}s')

    leak = set(json.load(open(f'{OUT}/panel_in_nplib1.json'))) if os.path.exists(f'{OUT}/panel_in_nplib1.json') else set()
    rows = {}
    for m in panel:
        cs = m['cands']
        if len(cs) < 2 or m['mid'] not in res:
            continue
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        fp = np.array([c['fp'] for c in cs], float)
        sm = [c['smiles'] for c in cs]
        g = np.nanmean(np.vstack([[gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm] for t in ('stock', 'ft2')]), 0)
        if not np.isfinite(fp[ti]) or not np.isfinite(g[ti]):
            continue
        grp = 'SEEN by MIST' if m['mid'] in leak else 'UNSEEN'
        add = lambda k, v: rows.setdefault(f'{grp:12s} | {k}', []).append(v)  # noqa: E731
        for kind in ('ll', 'cos'):
            v = np.array([res[m['mid']].get(s, {}).get(kind, np.nan) for s in sm])
            add(f'MIST {kind} alone', rr_of(np.where(np.isfinite(v), v, -1e9), ti))
            base = _z(fp) + 1.25 * _z(g)
            for mu in (0.25, 0.5, 1.0, 2.0):
                add(f'R + {mu} MIST {kind}', rr_of(base + mu * _z(v), ti))
        add('FP alone', rr_of(fp, ti))
        add('R (FP + 1.25 GLACIER ens)', rr_of(_z(fp) + 1.25 * _z(g), ti))
    for k, v in sorted(rows.items()):
        print(f'{k:44s} | n {len(v)} | MRR {np.mean(v):.4f} | top1 {np.mean([x == 1 for x in v]):.3f}')


if __name__ == '__main__':
    main()
