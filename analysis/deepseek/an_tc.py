"""AN_TC: test-time calibration of the p531s neural rank-1 swap (cell 41 arm a) on lists whose leader is known right.
Bench = web1208 v69 real pipeline lists (195 leak-free timsTOF molecules, truth flag, pipeline final_rank).
Scores: CV checkpoints (models never saw the molecule = like non-library hidden lists) and, if present,
deployed final checkpoints (an_tc_score.py; models saw the molecule = like library-matched hidden lists).
Per seed: split molecules C/A 50/50. Null set = C lists whose leader is right (mimics library lists, leader known right).
Rules applied to A (CV scores): R0 shipped (4/4 agree, top-k by agreed margin, k = 5.5% of A = 15 of ~270),
TCq (4/4 agree and agreed margin > q-quantile of the null margins, no cap), TCw (calibrated weights).
Controls: null drawn from random C lists (leader right or not), and null margins shuffled across lists.
usage: python analysis/deepseek/an_tc.py      -> work/an_tc.json
"""
import json, math, random, collections, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
W = Path('analysis/deepseek/work'); SC = ('v10', 'v9', 'cp', 'v11'); LAMS = dict(v10=.48, v9=.22, cp=.16, v11=.14)


def load(fn):
    rows = pd.read_pickle(W / fn)['rows']
    return {r['qk']: {k: {s: float(r[s][i]) for s in SC} for i, k in enumerate(r['keys'])} for r in rows}


cand = pd.read_parquet(W / 'web1208_v69_cands.parquet').sort_values(['qk', 'final_rank'])
cv = load('web1208_v69_scores.pkl')
fin = load('an_tc_v69_final.pkl') if (W / 'an_tc_v69_final.pkl').exists() else None
fcache = {}
def form(s):
    if s not in fcache:
        m = Chem.MolFromSmiles(s); fcache[s] = CalcMolFormula(m) if m is not None else None
    return fcache[s]


def z(vals):
    a = np.array(vals, float); ok = np.isfinite(a)
    if ok.sum() < 2: return np.zeros_like(a)
    mu, sd = a[ok].mean(), a[ok].std()
    return np.where(ok, (a - mu) / (sd if sd > 0 else 1), 0.0)


L = {}
for qk, g in cand.groupby('qk'):
    keys, smi, tr = g.skey.tolist()[:25], g.smiles.tolist()[:25], g.is_truth.tolist()[:25]
    if qk not in cv or len(keys) < 2: continue
    L[qk] = dict(keys=keys, smi=smi, truth=(tr.index(1) if 1 in tr else None))


def swap_stat(qk, S, w=None):
    """arm-a challenger: same formula, beats leader on all 4 raw scores; metric = min z gap (w None) or w-fused z gap."""
    d = L[qk]; sc = S.get(qk)
    if sc is None: return None
    ks = d['keys']; Z = {s: z([sc.get(k, {}).get(s, np.nan) for k in ks]) for s in SC}
    raw = lambda i, s: sc.get(ks[i], {}).get(s, np.nan)
    if not all(math.isfinite(raw(0, s)) for s in SC): return None
    f0 = form(d['smi'][0]); best = None
    for i in range(1, len(ks)):
        if form(d['smi'][i]) != f0 or ks[i] == ks[0]: continue
        if not all(math.isfinite(raw(i, s)) and raw(i, s) > raw(0, s) for s in SC): continue
        m = min(Z[s][i] - Z[s][0] for s in SC) if w is None else sum(w[s] * (Z[s][i] - Z[s][0]) for s in SC)
        if best is None or m > best[0]: best = (m, i)
    return best


def rr(qk, pos):
    t = L[qk]['truth']
    if t is None: return 0.0
    order = list(range(len(L[qk]['keys'])))
    if pos is not None: order.remove(pos); order.insert(0, pos)
    return 1.0 / (order.index(t) + 1)


def apply(A, S, thr=None, k=None, w=None):
    st = [(swap_stat(q, S, w), q) for q in A]; st = [(s, q) for s, q in st if s is not None]
    st.sort(key=lambda t: -t[0][0])
    fire = st[:k] if k is not None else [(s, q) for s, q in st if s[0] > thr]
    d = sum(rr(q, s[1]) - rr(q, None) for s, q in fire)
    win = sum(1 for s, q in fire if L[q]['truth'] == s[1]); loss = sum(1 for s, q in fire if L[q]['truth'] == 0)
    return d, len(fire), win, loss


def fit_w(C, S):
    """grid over the 4-simplex (step .1): weights whose fused z ranks the KNOWN-RIGHT leader highest among same-formula."""
    best = None
    grid = [(a, b, c, round(1 - a - b - c, 1)) for a in np.arange(0, 1.01, .1) for b in np.arange(0, 1.01 - a, .1)
            for c in np.arange(0, 1.01 - a - b, .1)]
    Zs = []
    for q in C:
        sc = S.get(q); ks = L[q]['keys']
        if sc is None: continue
        f0 = form(L[q]['smi'][0]); idx = [i for i in range(len(ks)) if form(L[q]['smi'][i]) == f0]
        if len(idx) < 2: continue
        Zs.append(np.array([z([sc.get(ks[i], {}).get(s, np.nan) for i in idx]) for s in SC]))  # 4 x n, leader = col 0
    for g in grid:
        wv = np.array(g); acc = np.mean([float(np.argmax(wv @ Zq) == 0) for Zq in Zs]) if Zs else 0
        if best is None or acc > best[0]: best = (acc, g)
    return dict(zip(SC, best[1]))


out = {}
for null_src in (['cv', 'final'] if fin else ['cv']):
    Snull = cv if null_src == 'cv' else fin
    res = collections.defaultdict(list)
    for seed in range(200):
        rnd = random.Random(seed); ks = sorted(L); rnd.shuffle(ks); C, A = ks[:len(ks) // 2], ks[len(ks) // 2:]
        right = [q for q in C if L[q]['truth'] == 0]
        null = [s[0] for s in (swap_stat(q, Snull) for q in right) if s is not None]
        rnull = [s[0] for s in (swap_stat(q, Snull) for q in rnd.sample(C, len(right))) if s is not None]
        k = max(1, round(0.055 * len(A)))
        res['R0_cap'].append(apply(A, cv, k=k))
        for qn in (1.0, 0.95, 0.9):
            thr = np.quantile(null, qn) if null else np.inf
            res[f'TC_q{qn}'].append(apply(A, cv, thr=thr))
            thr_r = np.quantile(rnull, qn) if rnull else np.inf
            res[f'CTRL_randnull_q{qn}'].append(apply(A, cv, thr=thr_r))
        res['n_null'].append((len(null), 0, 0, 0))
        if seed < 40:
            w = fit_w(right, Snull)
            nullw = [s[0] for s in (swap_stat(q, Snull, w) for q in right) if s is not None]
            res['TCw_q1.0'].append(apply(A, cv, thr=(max(nullw) if nullw else np.inf), w=w))
            res.setdefault('w', []).append(tuple(w[s] for s in SC))
    summ = {}
    for name, v in res.items():
        if name == 'w':
            summ[name] = collections.Counter(v).most_common(3); continue
        a = np.array(v, float)
        summ[name] = dict(dMRR_per_mol=round(a[:, 0].mean() / (len(L) / 2), 5), P_gt0=round(float((a[:, 0] > 0).mean()), 3),
                          P_lt0=round(float((a[:, 0] < 0).mean()), 3), fires=round(a[:, 1].mean(), 2),
                          wins=round(a[:, 2].mean(), 2), losses=round(a[:, 3].mean(), 2))
    out[f'null_from_{null_src}'] = summ
out['n_lists'] = len(L); out['leader_right'] = sum(1 for q in L if L[q]['truth'] == 0)
out['truth_at_2_25'] = sum(1 for q in L if L[q]['truth'] not in (None, 0))
json.dump(out, open(W / 'an_tc.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
