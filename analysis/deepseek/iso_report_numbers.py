"""Report numbers for big_isomer.md: rank-band decomposition, promotion ceiling, per-library top1.

Bands: rk1 share; band mass (sum 1/rk) and promotion gain (sum 1-1/rk) for ranks 2-5 and 6-25.
The promotion gain is the oracle score delta if every truth in that band were moved to rank 1
(MRR units, directly comparable to the leaderboard MRR@25 because it is a mean of 1/rank).
"""
import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


def ranks(s, ti):
    s = np.asarray(s, float)
    t = s[ti]
    return 1 + (s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()


mols = json.load(open(os.path.join(B, 'bench.json')))
MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
PR = json.load(open(os.path.join(W, 'iso_prop_scores.json')))
MS = json.load(open(os.path.join(W, 'iso_multispec_scores.json')))

rows = []
for m in mols:
    if len(m['cands']) < 2:
        continue
    ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
    pop = np.array([c['pop'] for c in m['cands']], float)
    pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)

    def v(d):
        return np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']] for c in m['cands']], float)
    mf = v(MF['metfrag'][m['mid']])
    rows.append(dict(mid=m['mid'], lib=m['lib'], ti=ti, n=len(m['cands']), pop=pop, mf=mf,
                     prop=v(PR['prop'][m['mid']]), nf=v(PR['nfrag'][m['mid']]),
                     cmn=v(MS['min'][m['mid']]), cls=v(MS['logsum'][m['mid']])))

S = {
    'pop': lambda r: r['pop'],
    'metfrag': lambda r: r['mf'],
    'pop+metfrag': lambda r: z(r['pop']) + z(r['mf']),
    'pop+metfrag_cap': lambda r: z(r['pop']) + z(r['mf'] / np.log1p(np.maximum(r['nf'], 1.0))),
    'pop+prop': lambda r: z(r['pop']) + z(r['prop']),
    'pop+cov_min': lambda r: z(r['pop']) + z(r['cmn']),
}

print('n=%d molecules, median %d candidates (all same-formula rivals by construction)'
      % (len(rows), np.median([r['n'] for r in rows])))
print('\nrank-band decomposition  (all numbers are mean-of-1/rank, i.e. MRR units)')
print('%-18s %7s %9s %9s %9s %9s %9s' % ('scorer', 'top1', 'mass2-5', 'gain2-5', 'mass6-25', 'gain6-25', 'MRR'))
for name, fn in S.items():
    rk = np.array([ranks(fn(r), r['ti']) for r in rows], float)
    inv = 1 / rk
    b25 = (rk >= 2) & (rk <= 5)
    b25_ = (rk >= 6) & (rk <= 25)
    print('%-18s %7.3f %9.4f %9.4f %9.4f %9.4f %9.4f' % (
        name, (rk == 1).mean(), inv[b25].sum() / len(rk), ((1 - inv[b25]).sum()) / len(rk),
        inv[b25_].sum() / len(rk), ((1 - inv[b25_]).sum()) / len(rk), inv.mean()))

print('\nrank histogram under pop+metfrag (top of the list)')
rk = np.array([ranks(S['pop+metfrag'](r), r['ti']) for r in rows], float)
for a, b in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 25), (26, 999)):
    k = int(((rk >= a) & (rk <= b)).sum())
    print('  ranks %3d-%3d: %4d (%.1f%%)  mass %.4f' % (a, b, k, 100 * k / len(rk),
                                                       ((1 / rk)[(rk >= a) & (rk <= b)].sum()) / len(rk)))

print('\nper-library top1 / MRR for the three survivors')
libs = sorted({r['lib'] for r in rows})
print('%-18s' % 'scorer' + ''.join('%14s' % l[:13] for l in libs))
for name in ('pop+metfrag', 'pop+metfrag_cap', 'pop+prop', 'pop+cov_min'):
    fn = S[name]
    cells = []
    for l in libs:
        sub = [r for r in rows if r['lib'] == l]
        kr = np.array([ranks(fn(r), r['ti']) for r in sub], float)
        cells.append('%.3f/%.3f' % ((kr == 1).mean(), (1 / kr).mean()))
    print('%-18s' % name + ''.join('%14s' % c for c in cells))

band = ((1 / rk)[(rk >= 2) & (rk <= 5)].sum()) / len(rk)
print('\nscore arithmetic check from TASK_BIG_COMMON: rank1 0.440 + 2-5 0.037 + 6-25 0.001 = %.3f (LB 0.511)'
      % (0.440 + 0.037 + 0.001))
print('  => implied rank-1 share at LB 0.511 with a 0.038 tail is about %.3f (HANDOFF line 2271 says ~0.471)'
      % (0.511 - 0.038))
print('\nhidden-test band mass 0.037 (ranks 2-5) vs bench band mass %.4f under pop+metfrag -> '
      'bench gains overstate hidden gains by ~%.1fx' % (band, band / 0.037))
