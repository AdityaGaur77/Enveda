"""Second-stage analysis of the iso_prop scores (no rescoring): is there ANY pairwise isomeric signal?

Q1  Pairwise discrimination: on (truth, documented rival) pairs that the documentation prior gets WRONG
    (pop(rival) > pop(truth)), how often does each scorer put the truth first?  Random = 50 %.
Q2  Paired bootstrap of the fusion MRR differences (same molecules, so paired).
Q3  Corrected margin analysis: a leader move is worth +0.5*(precision of the new pick - precision of the leader)
    on the fired subset, both measured.
Q4  How much is a perfect leader-move worth on this bench (oracle), and how often is the truth at rank 2?
"""
import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
rng = np.random.default_rng(11)


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


mols = json.load(open(os.path.join(B, 'bench.json')))
MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
PR = json.load(open(os.path.join(W, 'iso_prop_scores.json')))

rows = []
for m in mols:
    if len(m['cands']) < 2:
        continue
    ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
    pop = np.array([c['pop'] for c in m['cands']], float)
    pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
    vec = lambda d: np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']]
                              for c in m['cands']], float)
    mf = vec(MF['metfrag'][m['mid']])
    pr = vec(PR['prop'][m['mid']])
    nf = vec(PR['nfrag'][m['mid']])
    rows.append(dict(mid=m['mid'], ti=ti, pop=pop, mf=mf, pr=pr,
                     cap=mf / np.log1p(np.maximum(nf, 1.0))))

SC = {
    'pop': (lambda r: r['pop'], 1),
    'metfrag': (lambda r: r['mf'], -1),
    'prop': (lambda r: r['pr'], -1),
    'metfrag_cap': (lambda r: r['cap'], -1),
    'pop+metfrag': (lambda r: z(r['pop']) + z(r['mf']), -1),
    'pop+metfrag_cap': (lambda r: z(r['pop']) + z(r['cap']), -1),
    'pop+prop': (lambda r: z(r['pop']) + z(r['pr']), -1),
}

# ---------------- Q1 pairwise discrimination on prior-wrong pairs
print('Q1  pairwise accuracy on pairs where the pop prior ranks a rival above the truth')
print('    %-18s %7s %7s %7s   %7s' % ('scorer', 'pairs', 'acc', 'ci90', 'mols'))
for name, (fn, _) in SC.items():
    hits = []
    by_mol = {}
    for r in rows:
        s = fn(r)
        t = s[r['ti']]
        for j, c in enumerate(range(len(s))):
            if j == r['ti']:
                continue
            if not (r['pop'][j] > r['pop'][r['ti']]):
                continue
            h = 1.0 if t > s[j] else (0.5 if t == s[j] else 0.0)
            hits.append(h)
            by_mol.setdefault(r['mid'], []).append(h)
    hits = np.array(hits)
    keys = list(by_mol)
    boots = []
    for _ in range(1000):
        pick = rng.choice(len(keys), len(keys), replace=True)
        v = [x for k in pick for x in by_mol[keys[k]]]
        boots.append(np.mean(v))
    print('    %-18s %7d %7.3f [%.3f,%.3f] %7d' % (
        name, len(hits), hits.mean(), np.percentile(boots, 5), np.percentile(boots, 95), len(keys)))

# ---------------- Q2 paired bootstrap of MRR differences
def rr_vec(r, s):
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
    t = s[r['ti']]
    return 1 / (1 + (s > t).sum() + (s[np.arange(len(s)) != r['ti']] == t).sum())


print('\nQ2  MRR and paired bootstrap vs pop+metfrag (per molecule, 2000 resamples)')
base = np.array([rr_vec(r, SC['pop+metfrag'][0](r)) for r in rows])
for name, (fn, _) in SC.items():
    v = np.array([rr_vec(r, fn(r)) for r in rows])
    d = v - base
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print('    %-18s MRR %.4f   dMRR vs pop+mf %+.4f  ci90 [%+.4f,%+.4f]' % (
        name, v.mean(), d.mean(), np.percentile(boots, 5), np.percentile(boots, 95)))

# ---------------- Q3 corrected margin analysis
print('\nQ3  leader-move analysis (rival with the best fragment score replaces the pop leader)')
print('    %-14s %6s %6s %8s %9s %9s %10s' % ('scorer', 'thr', 'fires', 'prec_new', 'prec_lead', 'dRR/move', 'dMRR all'))
for name in ('metfrag', 'prop', 'pop+metfrag', 'pop+metfrag_cap'):
    fn = SC[name][0]
    for thr in (1.0, 1.5, 2.0, 2.5):
        fires = new_ok = lead_ok = 0
        for r in rows:
            s = fn(r)
            lead = int(np.nanargmax(r['pop']))
            best = int(np.nanargmax(s))
            if best == lead or s[best] - s[lead] < thr:
                continue
            fires += 1
            new_ok += int(best == r['ti'])
            lead_ok += int(lead == r['ti'])
        if not fires:
            continue
        pn, pl = new_ok / fires, lead_ok / fires
        print('    %-14s %6.1f %6d %8.3f %9.3f %+9.3f %+10.4f' % (
            name, thr, fires, pn, pl, 0.5 * (pn - pl), 0.5 * (new_ok - lead_ok) / len(rows)))

# ---------------- Q4 oracle
rk = np.array([1 + int((r['pop'] * -1 > (r['pop'] * -1)[r['ti']]).sum()) for r in rows])
print('\nQ4  pop-prior truth rank: top1 %.3f  top2 %.3f  top3 %.3f  top5 %.3f' % (
    (rk == 1).mean(), (rk <= 2).mean(), (rk <= 3).mean(), (rk <= 5).mean()))
print('    oracle dMRR if all pop-rank-2 truths move to 1: %+.4f' % np.where(rk == 2, 0.5, 0.0).mean())
print('    oracle dMRR if all pop-rank-2/3 truths move to 1: %+.4f' % np.where(
    rk == 2, 0.5, np.where(rk == 3, 2 / 3, 0.0)).mean())
# where the truth sits when the *fragment* leaders disagree
