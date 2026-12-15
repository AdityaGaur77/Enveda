"""T13_NEG final table: region MRR, shipped arm a, skip-arm-a, 3/4 loosening, top-5 guard.

Also the added-fire-only jitter control (n1 standard: same region, same fire count,
preserves the challenger-rank mix) for the one new lever.
"""
import json, sys
from pathlib import Path

import numpy as np

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
sys.path.insert(0, str(R / 'analysis/deepseek'))
import n1_leakfree as n
import t13_neg_price as tp

c41 = n.load_c41()
Qs, spectra = n.load_lists(c41, 'san')
n.prepare_votes(Qs, c41)
Qp, _ = n.load_lists(c41, 'nnpop')
n.prepare_votes(Qp, c41)
NEG = tp.NEG

scene = c41['_c2_chem']()
formula, key = scene


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def mrrs(Q):
    d = {x['qk']: x for x in Q}
    return d, sum(rr(d[q]['t']) for q in NEG) / len(NEG), sum(rr(d[q]['t']) > 0 for q in NEG)


def after_price(d, r):
    """MRR delta of promoting the candidate at 1-based rank r (the challenger actually picked)."""
    L = list(dict.fromkeys(d['S'][:25]))
    if not d['t'] or r < 1 or r > len(L):
        return 0.0, None
    truth_smi = d['S'][d['t'] - 1]
    chal = L[r - 1]
    L1 = [chal, L[0]] + [s for s in L[1:] if s != chal]
    pos = L1.index(truth_smi) + 1 if truth_smi in L1 else 0
    return rr(pos) - rr(d['t']), pos


def price_set(Q, picks, region, rng, draws=2000):
    d = {x['qk']: x for x in Q}
    deltas, rows = {}, {}
    for q, r in picks.items():
        v, pos = after_price(d[q], r)
        deltas[q] = v
        rows[q] = dict(rank=int(r), t=d[q]['t'], h=d[q]['h'], delta=round(v, 4), after=pos)
    units = sum(deltas.values())
    halves = [sum(v for q, v in deltas.items() if d[q]['h'] == h) for h in (0, 1)]
    ranks = [picks[q] for q in picks]
    qks = list(region)
    null = []
    for _ in range(draws):
        sel = rng.choice(len(qks), size=len(ranks), replace=False)
        tot = 0.0
        for si, r in zip(sel, ranks):
            v, _ = after_price(d[qks[si]], r)
            tot += v
        null.append(tot)
    null = np.asarray(null)
    return dict(fires=len(picks), fix=int(sum(v > 1e-12 for v in deltas.values())),
                hurt=int(sum(v < -1e-12 for v in deltas.values())),
                units=round(float(units), 4), h0=round(float(halves[0]), 4), h1=round(float(halves[1]), 4),
                jit_mean=round(float(null.mean()), 4), jit_p95=round(float(np.quantile(null, .95)), 4),
                p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 4),
                rows=rows)


def run(tag, Q):
    d, base_mrr, present = mrrs(Q)
    print(f'\n== {tag}: base MRR@25 = {base_mrr:.4f}, truth present {present}/11')
    out = {'base_mrr': round(base_mrr, 4), 'present': present}
    # shipped arm a 4/4
    p44 = {q: r for q in NEG if (r := tp.analyse(d[q])[0])}
    out['arm_a_4_4'] = price_set(Q, p44, NEG, np.random.default_rng(1313))
    # 3/4 votes
    p34 = {q: r for q in NEG if (r := tp.analyse(d[q], votes_min=3)[0])}
    out['arm_a_3_4'] = price_set(Q, p34, NEG, np.random.default_rng(1313))
    # 3/4 added-only
    added34 = {q: p34[q] for q in p34 if q not in p44}
    out['added_3_4'] = price_set(Q, added34, NEG, np.random.default_rng(1313)) if added34 else None
    # top-5 rank guard on the 4/4 rule
    p5 = {q: r for q in NEG if (r := tp.analyse(d[q], ranks=range(1, 5))[0])}
    out['arm_a_top5'] = price_set(Q, p5, NEG, np.random.default_rng(1313))
    # skip arm a
    out['skip_arm_a'] = dict(fires=0, fix=0, hurt=0, units=0.0,
                             h0=0.0, h1=0.0, jit_mean=0.0, jit_p95=0.0, p_ge=1.0, rows={})
    for k in ('arm_a_4_4', 'arm_a_3_4', 'added_3_4', 'arm_a_top5'):
        v = out[k]
        if v is None:
            print(f'  {k:12s} no added fire')
            continue
        print(f'  {k:12s} fires {v["fires"]:2d} fix/hurt {v["fix"]}/{v["hurt"]}  units {v["units"]:+.4f}  '
              f'halves {v["h0"]:+.4f}/{v["h1"]:+.4f}  jit p95 {v["jit_p95"]:+.4f} p {v["p_ge"]:.3f}')
        if v['rows']:
            print('    ', v['rows'])
    print('  skip_arm_a   units 0.0000  -> MRR', round(base_mrr, 4))
    return out


res = {}
res['san'] = run('san', Qs)
res['nnpop'] = run('nnpop', Qp)

# identity of the PGFQ added fire
d = {x['qk']: x for x in Qs}
q = 'PGFQVSUSZHWQKV'
r, info = tp.analyse(d[q], votes_min=3)
L = list(dict.fromkeys(d[q]['S'][:25]))
tk = d[q]['keys'][d[q]['t'] - 1]
print('\nPGFQ added fire:', info)
print('  challenger at rank', r, 'key == truth key:', key(L[r - 1]) == tk, 'truth rank', d[q]['t'])
print('  challenger smiles:', L[r - 1])
print('  leader smiles      :', L[0])

# single-fire jitter detail
rng = np.random.default_rng(77)
null = []
for _ in range(2000):
    qq = NEG[rng.integers(len(NEG))]
    v, _ = after_price(d[qq], 4)
    null.append(v)
null = np.asarray(null)
print('\nadded-fire jitter (1 fire, rank 4, 11 lists): mean %.4f p95 %.4f p >=0.75 = %.3f'
      % (null.mean(), np.quantile(null, .95), (np.sum(null >= 0.75 - 1e-12) + 1) / 2001))

(W / 't13_neg_final.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf8')
print('\nwrote', W / 't13_neg_final.json')
