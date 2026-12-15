"""Offline judge for the public N-1c test-set network rerank (rogersjohnson l4-lam035 cell) and variants.
Bench = hardbench molecules; list = top 25 by the strong baseline A (work/siteloc/baseline.parquet).
py -3.11 -I -X utf8 analysis/n1c/bench_n1c.py  -> work/n1c/report.json
shortcut: edges are prefiltered by a binned (0.02 Da) cosine bound >= 0.35, then scored with the cell's exact greedy
modified cosine; a pair below the bound cannot reach TAU 0.6 in practice. Upgrade if TAU < 0.5 is tested.
"""
import json
import numpy as np, pandas as pd
from scipy import sparse

R = 'C:/Users/adity/Downloads/Enveda'
TMP = 'C:/Users/adity/AppData/Local/Temp/claude/61480f565c2418a6/d7acc883-a8d6-48c8-8072-f6d36e7ab807/scratchpad/hardbench'
rng = np.random.default_rng(0)

B = pd.read_parquet(f'{R}/work/siteloc/baseline.parquet')
st = np.load(f'{TMP}/struct.npz', allow_pickle=False)
pos = {int(p): i for i, p in enumerate(st['pids'])}
FP = st['fp'].astype(np.float32)
L, T, STR = {}, {}, {}
for mid, g in B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid', sort=False):
    g = g.head(25)
    L[mid] = np.array([pos[int(p)] for p in g.pid]); T[mid] = g.is_truth.values.astype(bool); STR[mid] = g.stratum.iloc[0]

S = pd.read_parquet(f'{R}/work/hardbench/bench_hard_spectra.parquet')
SP = {}
for (m, ad), g in S[S.adduct.isin(['[M+H]+', '[M-H]-'])].groupby(['mid', 'adduct']):
    if m not in L: continue
    pr = float(np.median(g.prec))
    mz = np.concatenate([np.asarray(x, float) for x in g.mz])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g['it']])
    k = mz < pr - 1.5; mz, it = mz[k], it[k]
    if not len(mz): continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
    SP.setdefault(m, {})[ad] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)


def mcos(a, b):   # verbatim logic of the public cell
    (ma, ia_, pa), (mb, ib, pb) = a, b; sh = pa - pb; cand = []
    for i in range(len(ma)):
        for off in (0.0, sh):
            lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
            for j in range(lo, hi): cand.append((ia_[i] * ib[j], i, j))
    cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s, n


EDGE = {}   # (x, y) -> best score over shared adducts, n >= 6
for ad in ('[M+H]+', '[M-H]-'):
    K = [m for m in SP if ad in SP[m]]
    rows, cols, val, cols2 = [], [], [], []
    for i, m in enumerate(K):
        u, w, pr = SP[m][ad]
        for sh in (0, 1):   # neighbour bins so a 0.01 Da tolerance cannot fall between bins
            rows += [i] * len(u); cols += list((u / 0.02).astype(int) + sh); val += list(w)
            cols2 += list(((pr - u) / 0.02).astype(int) + sh)
    X = sparse.csr_matrix((val, (rows, cols))); Y = sparse.csr_matrix((val, (rows, cols2)))
    P = (X @ X.T + Y @ Y.T).tocoo()
    pairs = [(i, j) for i, j, v in zip(P.row, P.col, P.data) if i < j and v >= 0.35]
    print(ad, len(K), 'mols', len(pairs), 'candidate pairs', flush=True)
    for i, j in pairs:
        s, n = mcos(SP[K[i]][ad], SP[K[j]][ad])
        if n >= 6:
            k = (K[i], K[j]) if K[i] < K[j] else (K[j], K[i]); EDGE[k] = max(EDGE.get(k, 0), s)
print('edges with n>=6:', len(EDGE), '>=0.6:', sum(v >= 0.6 for v in EDGE.values()), flush=True)

z = lambda v: (v - v.mean()) / (v.std() + 1e-9)


def tani(a, b):   # a (n, 2048), b (m, 2048) binary float
    inter = a @ b.T; return inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - inter, 1e-9)


def run(mids, LAM=0.35, TAU=0.6, topk=5, wpow=4, passes=1, agg='mean'):
    ms = set(mids); E = {}
    for (a, b), s in EDGE.items():
        if s >= TAU and a in ms and b in ms: E.setdefault(a, []).append((b, s)); E.setdefault(b, []).append((a, s))
    cur = {m: np.arange(len(L[m])) for m in mids}   # order = indices into L[m]
    for _ in range(passes):
        new = {}
        for m in mids:
            nb = E.get(m, []); o0 = cur[m]; n = len(o0)
            if not nb or n < 2: new[m] = o0; continue
            base = -np.log(np.arange(1, n + 1)); N = np.zeros(n); fa = FP[L[m][o0]]
            for b, w in nb:
                ob = cur[b][:topk]; p = 1 / np.arange(1, len(ob) + 1); p /= p.sum()
                Tm = tani(fa, FP[L[b][ob]])
                N += w ** wpow * ((Tm * p).sum(1) if agg == 'mean' else Tm.max(1))
            new[m] = o0[np.argsort(-(z(base) + LAM * z(N)), kind='stable')]
        cur = new
    rr0 = np.array([1 / (1 + np.flatnonzero(T[m])[0]) if T[m].any() else 0 for m in mids])
    rr1 = np.array([1 / (1 + np.flatnonzero(T[m][cur[m]])[0]) if T[m].any() else 0 for m in mids])
    return rr0, rr1, np.array([m in E for m in mids])


def report(tag, mids, **kw):
    rr0, rr1, has = run(mids, **kw); d = rr1 - rr0
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    r = dict(tag=tag, n=len(mids), with_nb=round(float(has.mean()), 3), base=round(float(rr0.mean()), 4),
             d=round(float(d.mean()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
             win=int((d > 0).sum()), lose=int((d < 0).sum()),
             r1_gain=int(((rr1 == 1) & (rr0 < 1)).sum()), r1_lost=int(((rr0 == 1) & (rr1 < 1)).sum()))
    print(json.dumps(r), flush=True); return r


ALL = sorted(L); out = []
assert len(ALL) > 2000 and sum(T[m].any() for m in ALL) > 0.8 * len(ALL)   # self-check: lists loaded, truth mostly in top 25
for strat in ('np', 'tims'):
    M = [m for m in ALL if STR[m] == strat]
    out.append(report(f'{strat} public cell LAM .35', M))
    for lam in (0.15, 0.25, 0.5, 0.75, 1.0): out.append(report(f'{strat} LAM {lam}', M, LAM=lam))
    for tau in (0.5, 0.7, 0.8): out.append(report(f'{strat} TAU {tau}', M, TAU=tau))
    for k in (1, 3, 10): out.append(report(f'{strat} topk {k}', M, topk=k))
    for wp in (1, 2, 8): out.append(report(f'{strat} wpow {wp}', M, wpow=wp))
    out.append(report(f'{strat} passes 2', M, passes=2)); out.append(report(f'{strat} passes 3', M, passes=3))
    out.append(report(f'{strat} agg max', M, agg='max'))
# hidden-test-like density: random 400-molecule subsets of the np stratum
M = [m for m in ALL if STR[m] == 'np']
for lam in (0.35, 0.75):
    ds = []
    for s in range(20):
        sub = list(np.random.default_rng(s).choice(M, 400, replace=False)); rr0, rr1, has = run(sub, LAM=lam)
        ds.append(((rr1 - rr0).mean(), has.mean()))
    out.append(dict(tag=f'np 400-subsets LAM {lam}', d=round(float(np.mean([a for a, _ in ds])), 4),
                    with_nb=round(float(np.mean([b for _, b in ds])), 3)))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(f'{R}/work/n1c/report.json', 'w'), indent=1)
