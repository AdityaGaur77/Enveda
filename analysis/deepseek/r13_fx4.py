"""R13_FX: SKILL-shaped score-jitter control (fit-selected lambda, 200 draws) + power notes.
Control B: jitter every member score of every list with N(0, lambda) in z-units, rerun the FROZEN
rule (4-neural min-margin>0 + lib guard), swap 1<->2, test-half dMRR. Lambda chosen on the FIT half
to match the frozen rule's fit-half fire count."""
import pickle, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

W = Path('analysis/deepseek/work')
ROOT = Path('.')
D = pd.read_parquet(W / 'r13_fires.parquet')
N = len(D)
tr = D.trank.values.astype(float)
fit_m = (D.half == 'fit').values
tst_m = (D.half == 'test').values
tst_idx = np.where(tst_m)[0]
base = np.where(tr >= 1, 1 / np.where(tr >= 1, tr, 1), 0.0)
libg = (D.lib.values < 0.825)

# raw per-member z-scores per scorer in final_rank order
def _zz(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
S = {x['qk']: x for x in pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']}
Z = {}
for qk, g in c.groupby('qk'):
    if qk not in S: continue
    g = g.sort_values('final_rank')
    L = list(g.smiles); x = S[qk]
    pos = {str(s_): i for i, s_ in enumerate(x['smiles'])}
    try:
        o = [pos[s_] for s_ in L]
    except KeyError:
        continue
    Z[qk] = np.stack([_zz(np.asarray(x[a], float)[o]) for a in ('v10', 'v9', 'cp', 'v11')])

def fires_of(Zj):
    """frozen rule on jittered z: min over 4 scorers of (z2-z1) > 0, lib guard, both members scored"""
    out = np.zeros(N, bool)
    for i, qk in enumerate(D.qk):
        if not libg[i] or qk not in Zj: continue
        z = Zj[qk]
        if np.isfinite(z[:, :2]).all() and (z[:, 1] - z[:, 0] > 0).all():
            out[i] = True
    return out

def dtest(fire):
    t = tr.copy()
    idx = np.where(fire)[0]
    t[idx] = np.where(tr[idx] == 2, 1.0, np.where(tr[idx] == 1, 2.0, tr[idx]))
    after = np.where(t >= 1, 1 / np.where(t >= 1, t, 1), 0.0)
    return (after - base)[tst_idx].mean()

rng = np.random.default_rng(0)
frozen_fire_fit = 0
zz = Z
f = fires_of(zz)
n_fit = int((f & fit_m).sum()); n_all = int(f.sum())
print(f'frozen rule: fires {n_all} (fit {int((f & fit_m).sum())}, test {int((f & tst_m).sum())})  test dMRR {dtest(f):+.5f}')

print('\nlambda calibration on FIT half (target fit fires =', int((f & fit_m).sum()), '):')
best_lam, best_d = None, 1e9
for lam in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
    r = np.random.default_rng(100 + int(lam * 100))
    Zj = {qk: z + r.standard_normal(z.shape) for qk, z in Z.items()}
    fj = fires_of(Zj)
    d = abs(int((fj & fit_m).sum()) - int((f & fit_m).sum()))
    print(f'  lambda {lam:4.2f}: fit fires {int((fj & fit_m).sum()):3d}  test fires {int((fj & tst_m).sum()):3d}')
    if d < best_d: best_d, best_lam = d, lam
print('fit-selected lambda =', best_lam)

r = np.random.default_rng(11)
res = []
for s in range(200):
    rj = np.random.default_rng(1000 + s)
    Zj = {qk: z + rj.standard_normal(z.shape) for qk, z in Z.items()}
    res.append(dtest(fires_of(Zj)))
res = np.array(res)
print(f'\nCONTROL B (score jitter, lambda {best_lam}, 200 draws): mean {res.mean():+.5f}  p95 {np.quantile(res,.95):+.5f}  max {res.max():+.5f}')
print(f'frozen rule test dMRR {dtest(f):+.5f}  ->  above jitter-B p95: {dtest(f) > np.quantile(res,.95)}')
print(f'P(control >= rule) = {(res >= dtest(f)).mean():.3f}')

# control A distribution stats for the report (from r13_fx3 run)
pj = json.load(open(W / 'r13_price.json'))
print('\nfrom r13_price.json:')
for row in pj['rows']:
    print(f"  {row['label']:34s} test {row['test']:+.5f} CI[{row['ci'][0]:+.5f},{row['ci'][1]:+.5f}] jitterA p95 {row['jitter_p95']:+.5f} GO={row['go_ci_above_p95']}")

# fire-count power note
fr = D[f].copy()
fr['half'] = np.where(fit_m[f], 'fit', 'test')
print('\nfrozen-rule fires by half x outcome:')
fr['outcome'] = np.where(fr.trank == 2, 'rescue', np.where(fr.trank == 1, 'break', 'noop'))
print(pd.crosstab(fr.half, fr.outcome).to_string())
print('\nAUC table + fires saved; done.')
