"""R14 plant gate 3 (final): panel keyed correctly, full price, 200-seed 50/50, jitter A+B, permutation."""
import pandas as pd, numpy as np, os, json, pickle, hashlib
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
rng = np.random.default_rng(20261209)

npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                      columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms'])
low = npd.kingdoms.fillna('').str.lower(); hask = low.str.len() > 0
arch = hask & low.str.contains('archaeplastida')
nonp = hask & ~low.str.contains('archaeplastida') & low.str.contains('fungi|metazoa|bacteria')
plant = set(npd.scorer_key[arch]); nonplant = set(npd.scorer_key[nonp]) - plant
NORG = npd.set_index('scorer_key')['n_organisms'].to_dict()
cls = lambda k: ('plant' if k in plant else ('nonplant' if k in nonplant else 'absent'))
WEAK = lambda l: cls(l) == 'nonplant' and NORG.get(l, 0) <= 1

def lists_v69():
    c = pd.read_parquet(os.path.join(W, 'web1208_v69_cands.parquet'))
    return {q: gg.sort_values('final_rank').skey.tolist() for q, gg in c.groupby('qk')}

def lists_rows(name):
    s = pickle.load(open(os.path.join(W, name), 'rb')); out = {}
    for row in s['rows']:
        ks = []
        for x in row['keys']:
            if x not in ks: ks.append(x)
        out[row['qk']] = ks
    return out

def tmap(csv):
    d = pd.read_csv(os.path.join(W, csv))
    return {r.qk: (str(r.truth) if isinstance(r.truth, str) else None) for r in d.itertuples()}

benches = {'v69': (lists_v69(), tmap('r14p_v69_anat.csv')),
           'np209': (lists_rows('web1208_np_scores.pkl'), tmap('r14p_np209_anat.csv')),
           'coco36': (lists_rows('web1208_coco_scores.pkl'), tmap('r14p_coco36_anat.csv'))}
mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet')); mc['molecule'] = mc['molecule'].astype(str)
pan_anat = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
for sc, gg in pan_anat.groupby('scenario'):
    L = {}
    for (s2, mol), g2 in mc.groupby(['scenario', 'molecule']):
        if s2 != sc: continue
        ks = []
        for k in g2.sort_values('rank').candidate_key:
            if k not in ks: ks.append(k)
        L[mol] = ks
    benches['panel/' + sc] = (L, {r.qk: (str(r.truth) if isinstance(r.truth, str) else None) for r in gg.itertuples()})

def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))

def rule(L, leaf=WEAK, maxalt=5):
    out, fires = {}, []
    for q, ks in L.items():
        cand = [i for i in range(1, min(maxalt, len(ks))) if cls(ks[i]) == 'plant']
        if ks and leaf(ks[0]) and cand:
            j = cand[0]
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = ks
    return out, fires

def st(L, T, leaf=WEAK, maxalt=5):
    b = mrr(L, T); new, fires = rule(L, leaf, maxalt); m = mrr(new, T)
    return dict(n=len(L), fires=len(fires), resc=sum(1 for q, j, a, c in fires if T.get(q) == c),
                brk=sum(1 for q, j, a, c in fires if T.get(q) == a),
                base=round(b, 4), new=round(m, 4), dm=round((m - b) * 100, 3)), fires

print('=== full-bench price, A4: lead nonplant-only with n_organisms<=1, first plant at ranks 2-5 -> rank 1 ===')
price = {}
for bn, (L, T) in benches.items():
    s, fires = st(L, T)
    price[bn] = s
    print(f'  {bn:38s} n {s["n"]:3d} fires {s["fires"]:2d} resc {s["resc"]:2d} brk {s["brk"]:2d} '
          f'{s["base"]:.4f}->{s["new"]:.4f} {s["dm"]:+.3f}pp')
json.dump(price, open(os.path.join(W, 'r14p_price_a4.json'), 'w'), indent=1)

# ---- 200-seed 50/50 with a small grid fit-selected on the fit half ----
GRID = {'A4': lambda: (WEAK, 5), 'A4r2': lambda: (WEAK, 3),
        'A': lambda: (lambda l: cls(l) == 'nonplant', 5),
        'Ar2': lambda: (lambda l: cls(l) == 'nonplant', 3)}
print('\n=== 200-seed 50/50: fit-select grid, test-half delta ===')
split = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    qs = sorted(L)
    gains, chosen, fires_test = [], [], []
    for seed in range(200):
        rs = np.random.default_rng(seed)
        flag = {q: bool(rs.integers(0, 2)) for q in qs}
        fit = [q for q in qs if flag[q]]; test = [q for q in qs if not flag[q]]
        Lf = {q: L[q] for q in fit}; Tf = {q: T[q] for q in fit}
        Lt = {q: L[q] for q in test}; Tt = {q: T[q] for q in test}
        best, best_dm = None, -9e9
        for gname in GRID:
            leaf, ma = GRID[gname]()
            s, _ = st(Lf, Tf, leaf, ma)
            if s['dm'] > best_dm:
                best, best_dm = gname, s['dm']
        leaf, ma = GRID[best]()
        stt, fires = st(Lt, Tt, leaf, ma)
        gains.append(stt['dm'] / 100.0); chosen.append(best); fires_test.append(stt['fires'])
    gains = np.array(gains)
    split[bn] = dict(mean=float(gains.mean()), ci_low=float(np.percentile(gains, 5)),
                     ci_high=float(np.percentile(gains, 95)), p_pos=float((gains > 0).mean()),
                     mean_fires=float(np.mean(fires_test)), top=sorted(set(chosen))[:4])
    print(f'  {bn:6s} mean {gains.mean()*100:+.3f}pp  CI5-95 [{np.percentile(gains,5)*100:+.3f},'
          f'{np.percentile(gains,95)*100:+.3f}]pp  P(>0) {float((gains>0).mean()):.2f}  '
          f'mean test fires {np.mean(fires_test):.1f}  chosen {pd.Series(chosen).value_counts().head(3).to_dict()}')

# ---- jitter controls ----
def jitterA(L, T, k, draws=200, maxalt=5):
    out = []
    qs = [q for q in L if len(L[q]) > 1]
    b = mrr(L, T)
    for _ in range(draws):
        pick = rng.choice(len(qs), size=min(k, len(qs)), replace=False)
        N = dict(L)
        for pi in pick:
            q = qs[pi]; ks = L[q]
            j = int(rng.integers(1, min(maxalt, len(ks) - 1) + 1))
            N[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
        out.append(mrr(N, T) - b)
    return np.array(out)

def jitterB(L, T, lam, draws=200):
    """Per-member score jitter: pseudo-score -rank over top-5, s' = s + lam*sd*N(0,1), re-rank, rerun A4."""
    out = []
    b = mrr(L, T)
    for _ in range(draws):
        J = {}
        for q, ks in L.items():
            n = min(5, len(ks))
            s = -np.arange(n, dtype=float)
            if n > 1:
                s = s + lam * float(np.std(s)) * rng.normal(size=n)
                order = np.argsort(-s, kind='stable')
                J[q] = [ks[i] for i in order] + list(ks[n:])
            else:
                J[q] = list(ks)
        new, _ = rule(J)
        out.append(mrr(new, T) - b)
    return np.array(out)

print('\n=== controls (200 draws each) ===')
ctl = {}
for bn in ('v69', 'np209', 'coco36'):
    L, T = benches[bn]
    k = price[bn]['fires']
    a = jitterA(L, T, k)
    bb = jitterB(L, T, 0.5)
    ctl[bn] = dict(arm=price[bn]['dm'] / 100, k=k, jitA_mean=float(a.mean()), jitA_p95=float(np.percentile(a, 95)),
                   jitA_max=float(a.max()), jitB_mean=float(bb.mean()), jitB_p95=float(np.percentile(bb, 95)),
                   jitB_max=float(bb.max()))
    print(f'  {bn:6s} arm {price[bn]["dm"]/100*100:+.3f}pp (k={k})  jitterA mean {a.mean()*100:+.3f} p95 {np.percentile(a,95)*100:+.3f} max {a.max()*100:+.3f}'
          f'  |  jitterB mean {bb.mean()*100:+.3f} p95 {np.percentile(bb,95)*100:+.3f} max {bb.max()*100:+.3f}')

# ---- permutation: same fire count, random lists/alt, how often >= resc and <= brk ----
print('\n=== permutation hit-rate ===')
perm = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    k = price[bn]['fires']; obs_r, obs_b = price[bn]['resc'], price[bn]['brk']
    qs = [q for q in L if len(L[q]) > 1]
    ge = 0; draws = 2000
    for _ in range(draws):
        pick = rng.choice(len(qs), size=min(k, len(qs)), replace=False)
        r = 0
        for pi in pick:
            q = qs[pi]; ks = L[q]
            j = int(rng.integers(1, min(5, len(ks) - 1) + 1))
            if T.get(q) == ks[j]: r += 1
        if r >= obs_r: ge += 1
    perm[bn] = dict(obs_resc=obs_r, p=ge / draws)
    print(f'  {bn:6s} observed resc {obs_r}/{k}; random fire set reaches >= that in {ge/draws:.3f} of draws')
json.dump(dict(price=price, split=split, controls=ctl, perm=perm),
          open(os.path.join(W, 'r14p_gate_final.json'), 'w'), indent=1)
print('\nsaved work/r14p_gate_final.json')
