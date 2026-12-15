"""Neighbourhood (MS-AGG style) test on leak-free v66-sim final lists: does a candidate's similarity to the rest of
its own list (centrality) separate the truth among ranks 1-5? score = -log(rank) + a * z(centrality); md5 split; jitter."""
import glob, hashlib
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
R = pd.concat([pd.read_parquet(f) for f in glob.glob('work/out_v66-sim*/rank_rows.parquet')])
R = R[R.final_rank <= 25].sort_values(['mid', 'final_rank'])
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
Q = []
for mid, g in R.groupby('mid'):
    ms = [Chem.MolFromSmiles(s) for s in g.smiles]
    if any(m is None for m in ms) or len(ms) < 6 or not g.is_truth.any():
        continue
    fps = [gen.GetFingerprint(m) for m in ms]
    S = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps]); np.fill_diagonal(S, np.nan)
    w = 1 / np.arange(1, len(ms) + 1)                          # neighbours weighted by their own rank
    cen = np.array([np.nansum(S[i] * w) / (w.sum() - w[i]) for i in range(len(ms))])
    Q.append(dict(mid=mid, t=np.asarray(g.is_truth) == 1, cen=cen, lib=float(g.lib_max.iloc[0]), src=g.src.iloc[0]))
def rr(o, t):
    h = [p for p, i in enumerate(o) if t[i]]; return 1 / (h[0] + 1) if h else 0
def m(S_, a, K=5, noise=None):
    v = []
    for q in S_:
        n = len(q['t']); c = q['cen'] if noise is None else noise[q['mid']]
        z = (c[:K] - c[:K].mean()) / (c[:K].std() + 1e-9)
        s = -np.log(np.arange(1, K + 1)) + a * z
        o = list(np.argsort(-s, kind='stable')) + list(range(K, n)); v.append(rr(o, q['t']))
    return np.mean(v)
fit = [q for q in Q if int(hashlib.md5(q['mid'].encode()).hexdigest(), 16) % 2 == 0]; tst = [q for q in Q if q not in fit]
A = [0, .1, .2, .3, .5, .75, 1, 1.5]
print('n', len(Q), 'base all %.4f' % m(Q, 0))
for a in A: print('a', a, 'all %.4f fit %.4f test %.4f' % (m(Q, a), m(fit, a), m(tst, a)))
b = max(A, key=lambda a: m(fit, a)); print('fit-best a', b, 'test gain %.4f' % (m(tst, b) - m(tst, 0)))
rng = np.random.default_rng(0); g_ = []
for _ in range(200):
    N = {q['mid']: rng.permutation(q['cen']) for q in Q}
    bb = max(A, key=lambda a: m(fit, a, noise=N)); g_.append(m(tst, bb, noise=N) - m(tst, 0))
print('jitter (permuted centrality) test gain mean %.4f p95 %.4f' % (np.mean(g_), np.quantile(g_, .95)))
for s_ in ('e180', 'np', 'lib'):
    sub = [q for q in Q if q['src'] == s_]; print(s_, len(sub), 'a=b gain %.4f' % (m(sub, b) - m(sub, 0)))
# np-only check (hidden test is mostly NP extracts): fit on np fit half, report np test half, with jitter
nf = [q for q in fit if q['src'] == 'np']; nt = [q for q in tst if q['src'] == 'np']
b2 = max(A, key=lambda a: m(nf, a)); gain = m(nt, b2) - m(nt, 0)
jj = []
for _ in range(200):
    N = {q['mid']: rng.permutation(q['cen']) for q in Q}
    bb = max(A, key=lambda a: m(nf, a, noise=N)); jj.append(m(nt, bb, noise=N) - m(nt, 0))
print('np only: fit', len(nf), 'test', len(nt), 'best a', b2, 'test gain %.4f | jitter mean %.4f p95 %.4f' % (gain, np.mean(jj), np.quantile(jj, .95)))
def per(S_, a):
    out = []
    for q in S_:
        out.append(m([q], a) - m([q], 0))
    return np.array(out)
for a in (0.3, 0.5):
    for name, S_ in (('all', Q), ('np', [q for q in Q if q['src'] == 'np']), ('e180', [q for q in Q if q['src'] == 'e180']),
                     ('lib<.825', [q for q in Q if q['lib'] < .825]), ('np lib<.825', [q for q in Q if q['src'] == 'np' and q['lib'] < .825])):
        d = per(S_, a); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        print(f'a {a} {name:12s} n {len(d):3d} gain {d.mean():+.4f} CI [{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}] wins {int((d>0).sum())} losses {int((d<0).sum())}')
# deployable gate: leader NP-likeness (pool_meta np_likeness by key; hidden test = natural products)
pm = pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'np_likeness']).drop_duplicates('key').set_index('key').np_likeness
lead = R[R.final_rank == 1].set_index('mid').key
for q in Q: q['npl'] = float(pm.get(lead.get(q['mid']), np.nan))
v = np.array([q['npl'] for q in Q]); print('leader npl coverage', np.isfinite(v).mean().round(3))
for s_ in ('np', 'e180', 'lib'):
    x = np.array([q['npl'] for q in Q if q['src'] == s_]); print(s_, 'npl median', np.nanmedian(x).round(2), 'finite', np.isfinite(x).mean().round(2))
for thr in (-1, 0, 0.5, 1):
    S_ = [q for q in Q if np.isfinite(q['npl']) and q['npl'] > thr]
    for a in (0.3, 0.5):
        d = per(S_, a); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        srcs = pd.Series([q['src'] for q in S_]).value_counts().to_dict()
        print(f'npl>{thr} a {a} n {len(d)} {srcs} gain {d.mean():+.4f} CI [{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}]')
# fair gate from the leader structure itself (hidden test = NPs; e180 = synthetic screening compounds)
from rdkit.Chem import rdMolDescriptors as rmd
ls = R[R.final_rank == 1].set_index('mid').smiles
for q in Q:
    mm = Chem.MolFromSmiles(ls[q['mid']]); q['fsp3'] = rmd.CalcFractionCSP3(mm)
    q['nN'] = sum(a.GetSymbol() == 'N' for a in mm.GetAtoms()); q['nO'] = sum(a.GetSymbol() == 'O' for a in mm.GetAtoms())
for s_ in ('np', 'e180', 'lib'):
    S_ = [q for q in Q if q['src'] == s_]
    print(s_, 'fsp3 med %.2f' % np.median([q['fsp3'] for q in S_]), 'N0 share %.2f' % np.mean([q['nN'] == 0 for q in S_]), 'O>N share %.2f' % np.mean([q['nO'] > q['nN'] for q in S_]))
for name, gate in (('fsp3>=.4', lambda q: q['fsp3'] >= .4), ('O>N', lambda q: q['nO'] > q['nN']), ('nN==0', lambda q: q['nN'] == 0),
                   ('O>N & fsp3>=.4', lambda q: q['nO'] > q['nN'] and q['fsp3'] >= .4)):
    for inside in (True, False):
        S_ = [q for q in Q if gate(q) == inside]
        d = per(S_, 0.5); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        print(f'{name:15s} {"in " if inside else "out"} n {len(d)} {pd.Series([q["src"] for q in S_]).value_counts().to_dict()} a.5 gain {d.mean():+.4f} CI [{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}]')
