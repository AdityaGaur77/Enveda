"""N3 screen: one-change rank-1 promotion rules on r5 clean, with jitter + shuffle controls."""
import sys, json, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, promote, price, stats, pick_delta, jitter, halves, K

D, F = build()
N = len(D)
h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}
halves_gain = lambda res: (
    sum(g for qk, j, g, t in res if h[idx[qk]] == 0) / max(1, int((h == 0).sum())),
    sum(g for qk, j, g, t in res if h[idx[qk]] == 1) / max(1, int((h == 1).sum())),
)
from a_lists import rr
base = sum(rr(d['t']) for d in D) / N
print(f'lists {N} baseline MRR {base:.5f}  t>0 {sum(d["t"]>0 for d in D)}')

JC = {}
def jit(nf):
    if nf not in JC:
        JC[nf] = jitter(D, nf, draws=2000)
    return JC[nf]

FEATS = [k for k in F[D[0]['qk']] if isinstance(F[D[0]['qk']][k], np.ndarray)]
rows = []
for key in FEATS:
    for sign in (1, -1):
        gfit, dl, nf_fit = pick_delta(D, F, key, sign)
        res = promote(D, F, key, dl, sign)
        st = stats(D, res)
        if st['fires'] < 5:
            continue
        gf, gt = halves_gain(res)
        j = jit(st['fires'])
        rows.append(dict(feat=key, sign=sign, delta=float(dl), **st, fit=gf, test=gt,
                         jit_p95=float(np.percentile(j, 95)), jit_mean=float(j.mean())))
rows.sort(key=lambda r: -r['gain'])
print('\n== top 25 by full-sample gain ==')
print(f'{"feat":20s} sg del  fire resc brk   gain    fit    test  jit95')
for r in rows[:25]:
    print(f'{r["feat"]:20s} {r["sign"]:+d} {r["delta"]:.2f} {r["fires"]:4d} {r["rescued"]:4d} {r["broke"]:3d} '
          f'{r["gain"]:+.4f} {r["fit"]:+.4f} {r["test"]:+.4f} {r["jit_p95"]:+.4f}')
json.dump(rows, open('analysis/deepseek/work/n3_screen.json', 'w'), indent=1)
print('\npass = gain>jit95, both halves>0, fires>=8:')
for r in rows:
    if r['gain'] > r['jit_p95'] and r['fit'] > 0 and r['test'] > 0 and r['fires'] >= 8:
        print(' PASS', r['feat'], r['sign'], r['delta'], r['fires'], round(r['gain'], 4),
              round(r['fit'], 4), round(r['test'], 4), 'jit95', round(r['jit_p95'], 4))
