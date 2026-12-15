"""Idea 3 test: cross-mode / cross-adduct FRAGMENT CONCORDANCE at rank 1.

A molecule acquired in both polarities (or with two adducts) ionises the same backbone, so the *same*
neutral fragments/losses should be explained twice.  For every candidate we measure, over each pair of
spectra that differ in mode or adduct, how much of the fragment set explained in one spectrum is also
explained in the other:

    ov   = |F_a & F_b| / min(|F_a|,|F_b|)                      (fragment-set overlap)
    iov  = sum(pred intensity of F_a & F_b) / min(sum p_a, sum p_b)   (intensity overlap, primary)

The deployed pipeline uses per-spectrum *mean* scores and a neutral-MASS sync for ranks 2-25; it never
requires that the same structural fragments explain two different acquisitions, and it never lets that
requirement touch rank 1.  This is a per-candidate physical consistency score, untrained.

Bench: work/isobench/bench.json (leak-free: rivals are documentation-ranked same-formula PubChem
structures, nothing is trained).  Evaluated on the 229 both-mode molecules and the 108 multi-adduct ones.

py -3.14 -X utf8 analysis/deepseek/iso_crossmode.py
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

B = base.B
W = base.W
TOL = base.TOL
SHIFTS = base.SHIFTS
H = base.H


def prep(spectra):
    out = []
    for s in spectra:
        mz = np.asarray(s['mz'], float)
        it = np.asarray(s['it'], float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        w = np.sqrt(it)
        o = np.argsort(mz)
        out.append(dict(mz=mz[o], w=w[o] / w.sum(),
                        cars=base.carriers(s['adduct'], 1 if s['mode'] == 'positive' else -1),
                        key=(s['mode'], s['adduct'])))
    return out


def score_one(args):
    smis, spectra = args
    preps = prep(spectra)
    out = {}
    for smi in smis:
        f = base.cand_features(smi)
        if f is None or len(preps) < 2:
            out[smi] = (float('nan'), float('nan'), 0)
            continue
        fm, pn, nfrag = f
        F, P = [], []
        for sp in preps:
            mf = np.zeros(len(fm), bool)
            for car in sp['cars']:
                for dh in SHIFTS:
                    shift = car + dh * H
                    idx = np.searchsorted(fm, sp['mz'] - shift)
                    for k in (-1, 0):
                        kk = np.clip(idx + k, 0, len(fm) - 1)
                        hit = np.abs((fm[kk] + shift) - sp['mz']) <= TOL
                        mf[kk[hit]] = True
            F.append(mf)
            P.append(float(pn[mf].sum()))
        ov, iov = [], []
        for i in range(len(preps)):
            for j in range(i + 1, len(preps)):
                if preps[i]['key'] == preps[j]['key']:
                    continue                      # only cross-mode / cross-adduct pairs
                a, b = F[i], F[j]
                u = (a | b).sum()
                if u == 0:
                    continue
                inter = a & b
                ov.append(float(inter.sum() / max(1, min(a.sum(), b.sum()))))
                den = min(P[i], P[j])
                iov.append(float(pn[inter].sum() / den) if den > 0 else 0.0)
        if not ov:
            out[smi] = (float('nan'), float('nan'), 0)
        else:
            out[smi] = (float(np.mean(ov)), float(np.mean(iov)), len(ov))
    return out


def main():
    t0 = time.time()
    mols = json.load(open(os.path.join(B, 'bench.json')))
    jobs = [([c['smiles'] for c in m['cands']],
             [dict(mz=s['mz'], it=s['it'], adduct=s['adduct'], mode=s['mode']) for s in m['spectra']])
            for m in mols]
    with Pool(base.PROCS, initializer=base._init) as P:
        res = P.map(score_one, jobs, chunksize=2)
    sc = {'ov': {}, 'iov': {}, 'npairs': {}}
    for m, r in zip(mols, res):
        sc['ov'][m['mid']] = {k: v[0] for k, v in r.items()}
        sc['iov'][m['mid']] = {k: v[1] for k, v in r.items()}
        sc['npairs'][m['mid']] = {k: v[2] for k, v in r.items()}
    json.dump(sc, open(os.path.join(W, 'iso_crossmode_scores.json'), 'w'))
    print('scored', len(res), 'molecules in', round(time.time() - t0), 's', flush=True)

    MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
    PR = json.load(open(os.path.join(W, 'iso_prop_scores.json')))
    rows = []
    for m in mols:
        if len(m['cands']) < 2:
            continue
        ti = next(k for k, c in enumerate(m['cands']) if c['truth'])

        def v(d):
            return np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']]
                             for c in m['cands']], float)
        pop = np.array([c['pop'] for c in m['cands']], float)
        pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
        npair = v(sc['npairs'][m['mid']])
        rows.append(dict(mid=m['mid'], lib=m['lib'], ti=ti, pop=pop, mf=v(MF['metfrag'][m['mid']]),
                         ov=v(sc['ov'][m['mid']]), iov=v(sc['iov'][m['mid']]),
                         prop=v(PR['prop'][m['mid']]),
                         cross=bool(np.nanmax(npair) > 0), npairs=int(np.nanmax(npair)) if len(npair) else 0))

    sub = [r for r in rows if r['cross']]
    print('molecules with >=1 cross-mode/adduct spectrum pair: %d / %d' % (len(sub), len(rows)))

    def rk(s, ti):
        s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
        t = s[ti]
        return 1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum())

    def fill(r, k):
        v = np.asarray(r[k], float)
        return np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)

    S = {
        'pop': lambda r: r['pop'],
        'pop+metfrag': lambda r: base.z(r['pop']) + base.z(r['mf']),
        'cross_ov': lambda r: fill(r, 'ov'),
        'cross_iov': lambda r: fill(r, 'iov'),
        'pop+metfrag+0.5ov': lambda r: base.z(r['pop']) + base.z(r['mf']) + 0.5 * base.z(fill(r, 'ov')),
        'pop+metfrag+1.0iov': lambda r: base.z(r['pop']) + base.z(r['mf']) + base.z(fill(r, 'iov')),
    }
    print('\nMRR on the cross-mode subset (n=%d)' % len(sub))
    for name, fn in S.items():
        v = np.array([1 / rk(fn(r), r['ti']) for r in sub])
        t1 = np.mean([rk(fn(r), r['ti']) == 1 for r in sub])
        print('  %-20s top1 %.3f  MRR %.4f' % (name, t1, v.mean()))

    print('\npairwise accuracy on prior-wrong pairs, cross-mode subset (random 0.5)')
    for name in ('pop+metfrag', 'cross_ov', 'cross_iov', 'pop+metfrag+1.0iov'):
        fn = S[name]
        hits = []
        for r in sub:
            s = np.asarray(fn(r), float)
            t = s[r['ti']]
            for j in range(len(s)):
                if j != r['ti'] and r['pop'][j] > r['pop'][r['ti']]:
                    hits.append(1.0 if t > s[j] else (0.5 if t == s[j] else 0.0))
        print('  %-20s %.3f (n=%d)' % (name, np.mean(hits), len(hits)))

    print('\ngate: concordance pick replaces the pop+metfrag leader at a margin (cross-mode subset)')
    for thr in (0.5, 1.0, 1.5, 2.0):
        fires = win = lead_ok = 0
        for r in sub:
            L = S['pop+metfrag'](r)
            C = base.z(fill(r, 'iov'))
            lead, pick = int(np.nanargmax(L)), int(np.nanargmax(C))
            if pick == lead or C[pick] - C[lead] < thr:
                continue
            fires += 1
            win += int(pick == r['ti'])
            lead_ok += int(lead == r['ti'])
        if fires:
            print('  thr %.1f fires %3d  prec_new %.3f  prec_lead %.3f  dRR/move %+.3f  dMRR %+.4f' % (
                thr, fires, win / fires, lead_ok / fires, 0.5 * (win - lead_ok) / fires,
                0.5 * (win - lead_ok) / len(sub)))


if __name__ == '__main__':
    main()
