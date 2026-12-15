"""Final numbers for big_isomer.md: one consistent table (eval_bench conventions: pessimistic ties).

pop = documentation prior of the bench (log1p SID + log1p PMID, the bench's own rival ordering)
metfrag = analysis/formula_eval/frag_rescore.py defaults (cached work/isobench/scores_metfrag.json)
prop = new bond-environment intensity-propensity F1 (iso_prop.py)
cap = metfrag / log1p(number of distinct predicted fragments)  (capacity normalisation)
covmin / covlogsum = coverage-only aggregation over the whole acquisition set (iso_multispec.py)
"""
import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
rng = np.random.default_rng(5)


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


def rank(s, ti):
    s = np.asarray(s, float)
    t = s[ti]
    return 1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum())   # pessimistic ties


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
    nf = v(PR['nfrag'][m['mid']])
    rows.append(dict(mid=m['mid'], lib=m['lib'], ti=ti, pop=pop, mf=mf, pr=v(PR['prop'][m['mid']]),
                     cap=mf / np.log1p(np.maximum(nf, 1.0)), cmn=v(MS['min'][m['mid']]),
                     cls=v(MS['logsum'][m['mid']]), ns=len(m['spectra'])))

S = {
    'pop': lambda r: r['pop'],
    'metfrag': lambda r: r['mf'],
    'prop': lambda r: r['pr'],
    'metfrag_cap': lambda r: r['cap'],
    'pop+metfrag': lambda r: z(r['pop']) + z(r['mf']),
    'pop+prop': lambda r: z(r['pop']) + z(r['pr']),
    'pop+metfrag_cap': lambda r: z(r['pop']) + z(r['cap']),
    'pop+metfrag+0.5prop': lambda r: z(r['pop']) + z(r['mf']) + 0.5 * z(r['pr']),
    'pop+cov_min': lambda r: z(r['pop']) + z(r['cmn']),
    'pop+cov_logsum': lambda r: z(r['pop']) + z(r['cls']),
}

print('%-22s %6s %6s %6s %7s  %s' % ('scorer', 'top1', 'top5', 'MRR', 'dMRR', 'rank-1 errs / at rank 2'))
base = np.array([1 / rank(S['pop+metfrag'](r), r['ti']) for r in rows])
for name, fn in S.items():
    rk = np.array([rank(fn(r), r['ti']) for r in rows])
    v = 1 / rk
    d = v - base
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    err = rk > 1
    print('%-22s %.3f  %.3f  %.4f  %+.4f [%+.4f,%+.4f]  %4d / %5.1f%%' % (
        name, (rk == 1).mean(), (rk <= 5).mean(), v.mean(), d.mean(),
        np.percentile(boots, 5), np.percentile(boots, 95), err.sum(), 100 * (rk[err] == 2).mean()))

# per-library MRR of the four scorers that matter
libs = sorted({r['lib'] for r in rows})
for name in ('pop+metfrag', 'pop+metfrag_cap', 'pop+prop', 'pop+cov_min'):
    fn = S[name]
    print('%-18s' % name + ''.join('%9.3f' % np.mean([1 / rank(fn(r), r['ti']) for r in rows if r['lib'] == l])
                                   for l in libs))

# within-bench oracle for a perfect rank-2->1 promotion under the two leaders
for name in ('pop', 'pop+metfrag'):
    fn = S[name]
    rk = np.array([rank(fn(r), r['ti']) for r in rows])
    print('%s: P(rank2)=%.3f -> oracle dMRR from promoting every rank-2 truth = %+.4f' % (
        name, (rk == 2).mean(), 0.5 * (rk == 2).mean()))

# nspec>=2 stratum, coverage aggregation only (the conjunction question)
sub = [r for r in rows if r['ns'] >= 2]
for name in ('pop+metfrag', 'pop+cov_min', 'pop+cov_logsum'):
    fn = S[name]
    print('nspec>=2 (n=%d) %-14s MRR %.4f' % (len(sub), name, np.mean([1 / rank(fn(r), r['ti']) for r in sub])))
