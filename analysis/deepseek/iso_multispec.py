"""Idea test 2: does using the molecule's WHOLE acquisition set JOINTLY (not averaged) separate isomers?

The deployed pipeline averages per-spectrum scores (neural mean, MetFrag mean) and never requires that a candidate
explains *every* spectrum of the same molecule. `cespread` tested that as a rank1-vs-rank2 veto and lost on the LB
(0.503 vs 0.511, one measurement, ~0.5 SE). This measures the *scorer* form of the same idea on the leak-free
isomer bench: same per-spectrum evidence as MetFrag (bond-cleavage coverage), aggregated by
  mean   (what is deployed)      sum of coverage / n
  min    (conjunction: worst spectrum must be explained)
  logsum (sum of logs, softer conjunction)
and asks which aggregation ranks the truth above documentation-ranked same-formula rivals.

Outputs analysis/deepseek/work/iso_multispec_scores.json and prints MRR / pairwise / margin tables.
py -3.14 -X utf8 analysis/deepseek/iso_multispec.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, r'C:\Users\adity\Downloads\Enveda\analysis\deepseek')
import iso_prop as base  # noqa: E402

ROOT = base.ROOT
B = base.B
W = base.W
TOL = base.TOL
SHIFTS = base.SHIFTS
H = base.H


def score_one(args):
    smis, spectra = args
    preps = []
    for s in spectra:
        mz = np.asarray(s['mz'], float)
        it = np.asarray(s['it'], float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        w = np.sqrt(it)
        order = np.argsort(mz)
        preps.append((mz[order], w[order] / w.sum(),
                      base.carriers(s['adduct'], 1 if s['mode'] == 'positive' else -1)))
    out = {}
    for smi in smis:
        f = base.cand_features(smi)
        if f is None or not preps:
            out[smi] = (0.0, 0.0, 0.0, 0)
            continue
        fm, pn, nfrag = f
        cov, prec = [], []
        for mz, ow, cars in preps:
            matched_frag = np.zeros(len(fm), bool)
            matched_peak = np.zeros(len(mz), bool)
            for car in cars:
                for dh in SHIFTS:
                    shift = car + dh * H
                    idx = np.searchsorted(fm, mz - shift)
                    for k in (-1, 0):
                        kk = np.clip(idx + k, 0, len(fm) - 1)
                        hit = np.abs((fm[kk] + shift) - mz) <= TOL
                        if hit.any():
                            matched_frag[kk[hit]] = True
                            matched_peak |= hit
            cov.append(float(ow @ matched_peak))
            prec.append(float(pn[matched_frag].sum()))
        cov = np.array(cov)
        out[smi] = (float(cov.mean()), float(cov.min()), float(np.log(cov + 0.02).mean()), nfrag)
    return out


def main():
    t0 = time.time()
    mols = json.load(open(os.path.join(B, 'bench.json')))
    jobs = [([c['smiles'] for c in m['cands']],
             [dict(mz=s['mz'], it=s['it'], adduct=s['adduct'], mode=s['mode']) for s in m['spectra']])
            for m in mols]
    with Pool(base.PROCS, initializer=base._init) as P:
        res = P.map(score_one, jobs, chunksize=2)
    keys = ('mean', 'min', 'logsum', 'nfrag')
    sc = {k: {} for k in keys}
    for m, r in zip(mols, res):
        for i, k in enumerate(keys):
            sc[k][m['mid']] = {s: v[i] for s, v in r.items()}
    json.dump(sc, open(os.path.join(W, 'iso_multispec_scores.json'), 'w'))
    print('scored', len(res), 'molecules in', round(time.time() - t0), 's', flush=True)

    # ---------------------------------------------------------------- evaluation
    MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
    libs = sorted({m['lib'] for m in mols})
    rows = []
    for m in mols:
        if len(m['cands']) < 2:
            continue
        ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
        pop = np.array([c['pop'] for c in m['cands']], float)
        pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)

        def vec(d):
            return np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']]
                             for c in m['cands']], float)
        rows.append(dict(mid=m['mid'], lib=m['lib'], ti=ti, pop=pop,
                         mf=vec(MF['metfrag'][m['mid']]),
                         mean=vec(sc['mean'][m['mid']]), mn=vec(sc['min'][m['mid']]),
                         ls=vec(sc['logsum'][m['mid']]), nspec=len(m['spectra'])))

    def rr(r, s):
        s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
        t = s[r['ti']]
        return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))

    tech = [
        ('metfrag_mean', lambda r: r['mf']),
        ('cov_min', lambda r: r['mn']),
        ('cov_logsum', lambda r: r['ls']),
        ('pop+metfrag_mean', lambda r: base.z(r['pop']) + base.z(r['mf'])),
        ('pop+cov_min', lambda r: base.z(r['pop']) + base.z(r['mn'])),
        ('pop+cov_logsum', lambda r: base.z(r['pop']) + base.z(r['ls'])),
        ('pop+0.5*min+0.5*mean', lambda r: base.z(r['pop']) + 0.5 * base.z(r['mn']) + 0.5 * base.z(r['mf'])),
    ]
    # single-CE / single-spectrum molecules cannot support a conjunction; report both strata
    for label, sub in (('ALL', rows), ('nspec>=2', [r for r in rows if r['nspec'] >= 2])):
        print(f'\n[{label}] n={len(sub)}')
        print(f"{'scorer':24s}" + ''.join(f'{l[:9]:>10s}' for l in libs) + f"{'ALL':>8s}")
        for name, fn in tech:
            row, allr = [], []
            for lib in libs:
                rs = [rr(r, fn(r)) for r in sub if r['lib'] == lib]
                row.append(np.mean(rs) if rs else float('nan'))
                allr += rs
            print(f'{name:24s}' + ''.join(f'{x:10.4f}' for x in row) + f'{np.mean(allr):8.4f}')

    # pairwise on prior-wrong pairs, min vs mean
    print('\npairwise accuracy on prior-wrong same-formula pairs (random = 0.5)')
    for name, fn in tech:
        hits = []
        for r in rows:
            s = np.asarray(fn(r), float)
            t = s[r['ti']]
            for j in range(len(s)):
                if j == r['ti'] or not (r['pop'][j] > r['pop'][r['ti']]):
                    continue
                hits.append(1.0 if t > s[j] else (0.5 if t == s[j] else 0.0))
        print(f'  {name:24s} {np.mean(hits):.3f}  (n={len(hits)})')

    # margin gate on the pop leader
    print('\nleader-move gate (fragment pick replaces the pop leader at a margin; prec must beat prec_lead)')
    for name in ('pop+metfrag_mean', 'pop+cov_min', 'pop+cov_logsum'):
        fn = dict(tech)[name]
        for thr in (1.0, 1.5, 2.0, 2.5):
            fires = win = lead_ok = 0
            for r in rows:
                s = fn(r)
                lead = int(np.nanargmax(r['pop']))
                best = int(np.nanargmax(s))
                if best == lead or s[best] - s[lead] < thr:
                    continue
                fires += 1
                win += int(best == r['ti'])
                lead_ok += int(lead == r['ti'])
            if not fires:
                continue
            print('  %-18s thr %.1f fires %4d  prec_new %.3f  prec_lead %.3f  dRR/move %+.3f  dMRR %+.4f' % (
                name, thr, fires, win / fires, lead_ok / fires, 0.5 * (win - lead_ok) / fires,
                0.5 * (win - lead_ok) / len(rows)))


if __name__ == '__main__':
    main()
