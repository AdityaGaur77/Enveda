"""R14 plant FINAL gate - plain rank1<->rank_j swap, A4 guard, all benches, 200-seed 50/50, jitter A+B.

Rule A4:
  leader is a non-plant-only NP (kingdoms present, no Archaeplastida, >=1 Fungi/Metazoa/Bacteria)
  leader has n_organisms <= 1
  first plant-provenance NP at ranks 2..5  ->  swap rank 1 and that rank (only those two move)

Jitter-B lambda: the rule's fire condition is invariant to small score jitter (the leader's provenance
does not change), so the fire count cannot identify lambda on a rank pseudo-score. lambda is therefore
fit to the quantity the control must match: the number of rank-1 changes the arm makes (2 on v69,
10 on np209). Both the churn and the resulting fire count are reported.
"""
import pandas as pd, numpy as np, os, json, pickle
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'

kt = pd.read_parquet(os.path.join(W, 'r14_plant_keys.parquet'))
plant = set(kt.loc[kt.plant == 1, 'k'])
nonplant = set(kt.loc[kt.nonplant == 1, 'k'])
NORG = dict(zip(kt.k, kt.norg.astype(int)))
cls = lambda k: ('plant' if k in plant else ('nonplant' if k in nonplant else 'absent'))
WEAK = lambda l: cls(l) == 'nonplant' and NORG.get(l, 0) <= 1
RAW = lambda l: cls(l) == 'nonplant'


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
    return {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in d.itertuples()}


benches = {'v69': (lists_v69(), tmap('r14p_v69_anat.csv')),
           'np209': (lists_rows('web1208_np_scores.pkl'), tmap('r14p_np209_anat.csv')),
           'coco36': (lists_rows('web1208_coco_scores.pkl'), tmap('r14p_coco36_anat.csv'))}
mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet')); mc['molecule'] = mc['molecule'].astype(str)
pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
plsc = {}
for (sc, mol), gg in mc.groupby(['scenario', 'molecule']):
    ks = []
    for k in gg.sort_values('rank').candidate_key:
        if k not in ks: ks.append(k)
    plsc.setdefault(sc, {})[mol] = ks
for sc, gg in pan.groupby('scenario'):
    benches['panel/' + sc] = (plsc[sc], {r.qk: (r.truth if isinstance(r.truth, str) else None)
                                         for r in gg.itertuples()})


def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))


def rule(L, leaf=WEAK, maxalt=5, mode='swap'):
    out, fires = {}, []
    for q, ks in L.items():
        cand = next((i for i in range(1, min(maxalt, len(ks))) if cls(ks[i]) == 'plant'), None)
        if ks and leaf(ks[0]) and cand is not None:
            j = cand
            out[q] = ([ks[j]] + ks[1:j] + [ks[0]] + ks[j + 1:]) if mode == 'swap' \
                else ([ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:])
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = list(ks)
    return out, fires


def st(L, T, **kw):
    b = mrr(L, T); new, fires = rule(L, **kw); m = mrr(new, T)
    return dict(n=len(L), fires=len(fires), resc=sum(T.get(q) == c for q, j, a, c in fires),
                brk=sum(T.get(q) == a for q, j, a, c in fires),
                base=round(b, 4), new=round(m, 4), dm=round((m - b) * 100, 3)), fires


def jit(L, lam, seed, top=25):
    """Per-member score jitter on the rank pseudo-score (top-`top` re-ranked)."""
    r = np.random.default_rng(seed); N = {}
    for q, ks in L.items():
        n = min(top, len(ks))
        if n > 1 and lam > 0:
            s = -np.arange(n, dtype=float)
            s = s + lam * float(np.std(s)) * r.normal(size=n)
            order = np.argsort(-s, kind='stable')
            N[q] = [ks[i] for i in order] + list(ks[n:])
        else:
            N[q] = list(ks)
    return N


print('=== full price, plain swap ===')
price = {}
for bn, (L, T) in benches.items():
    s, _ = st(L, T)
    price[bn] = s
    print(f'  {bn:38s} n {s["n"]:3d} fires {s["fires"]:2d} resc {s["resc"]:2d} brk {s["brk"]:2d} '
          f'{s["base"]:.4f}->{s["new"]:.4f} {s["dm"]:+.3f}pp')

print('\n=== same rule, rotate-to-2 mode (for the record) ===')
rot = {}
for bn, (L, T) in benches.items():
    s, _ = st(L, T, mode='rot')
    rot[bn] = s
    print(f'  {bn:38s} fires {s["fires"]:2d} resc {s["resc"]:2d} brk {s["brk"]:2d} {s["dm"]:+.3f}pp')

print('\n=== fire detail (plain swap) ===')
fires_all = {}
for bn, (L, T) in benches.items():
    s, fires = st(L, T)
    fires_all[bn] = [dict(q=q, alt_rank=j + 1, lead=a, lead_norg=NORG.get(a, 0), alt=c,
                          truth=T.get(q), resc=T.get(q) == c, brk=T.get(q) == a)
                     for q, j, a, c in fires]
    for f in fires_all[bn]:
        print(f'  {bn:34s} {f["q"]} alt@{f["alt_rank"]} lead {f["lead"]}(norg={f["lead_norg"]}) '
              f'alt {f["alt"]} truth {f["truth"]} resc={f["resc"]} brk={f["brk"]}')

GRID = {'A4': dict(maxalt=5), 'A4r2': dict(maxalt=3), 'A_raw': dict(maxalt=5, leaf=RAW)}
print('\n=== 200-seed 50/50: fit-select grid on fit half, score test half ===')
split = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    qs = sorted(L)
    gains, fires_t, chosen = [], [], []
    for seed in range(200):
        rs = np.random.default_rng(seed)
        fit = [q for q in qs if rs.integers(0, 2) == 0]
        test = [q for q in qs if q not in fit]
        Lf = {q: L[q] for q in fit}; Tf = {q: T.get(q) for q in fit}
        Lt = {q: L[q] for q in test}; Tt = {q: T.get(q) for q in test}
        best, bd = 'A4', -9e9
        for g, kw in GRID.items():
            s, _ = st(Lf, Tf, **kw)
            if s['dm'] > bd:
                best, bd = g, s['dm']
        s, _ = st(Lt, Tt, **GRID[best])
        gains.append(s['dm'] / 100.0); chosen.append(best); fires_t.append(s['fires'])
    g = np.array(gains)
    split[bn] = dict(mean=round(float(g.mean()) * 100, 3),
                     ci_low=round(float(np.percentile(g, 5)) * 100, 3),
                     ci_high=round(float(np.percentile(g, 95)) * 100, 3),
                     p_pos=round(float((g > 0).mean()), 3), mean_fires=round(float(np.mean(fires_t)), 2),
                     picks={k: chosen.count(k) for k in GRID})
    print(f'  {bn:6s} mean {g.mean()*100:+.3f}pp  CI5-95 [{np.percentile(g,5)*100:+.3f}, '
          f'{np.percentile(g,95)*100:+.3f}]  P(>0) {(g>0).mean():.2f}  '
          f'mean test fires {np.mean(fires_t):.1f}  {split[bn]["picks"]}')

print('\n=== Jitter-A: same fire count, random lists, random alt at ranks 2-5, 400 draws ===')
rngA = np.random.default_rng(777)


def jitterA(L, T, k, draws=400):
    b = mrr(L, T); qs = [q for q in L if len(L[q]) > 1]; out = []
    for _ in range(draws):
        pick = rngA.choice(len(qs), size=min(k, len(qs)), replace=False)
        N = dict(L)
        for pi in pick:
            q = qs[int(pi)]; ks = L[q]
            j = int(rngA.integers(1, min(5, len(ks) - 1) + 1))
            N[q] = [ks[j]] + ks[1:j] + [ks[0]] + ks[j + 1:]
        out.append((mrr(N, T) - b) * 100)
    return np.array(out)


print('=== Jitter-B (SKILL shape): per-member score jitter, 200 draws, lambda fit to rank-1 churn ===')
ctl = {}
for bn in ('v69', 'np209', 'coco36'):
    L, T = benches[bn]
    k = price[bn]['fires']; base = mrr(L, T)
    a = jitterA(L, T, k)
    rows = []
    for lam in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0):
        ch = np.mean([sum(1 for q in L if jit(L, lam, 900 + d)[q][0] != L[q][0]) for d in range(30)])
        fr = np.mean([len(rule(jit(L, lam, 900 + d))[1]) for d in range(30)])
        rows.append(dict(lam=lam, churn=round(float(ch), 1), fires=round(float(fr), 1)))
    lam_star = min(rows, key=lambda r: abs(r['churn'] - k))['lam']
    bs, fires_b = [], []
    for d in range(200):
        new, fs = rule(jit(L, lam_star, 3000 + d))
        bs.append((mrr(new, T) - base) * 100)
        fires_b.append(len(fs))
    b = np.array(bs)
    ctl[bn] = dict(arm=price[bn]['dm'], k=k, lam=lam_star,
                   lam_churn=[r for r in rows if r['lam'] == lam_star][0]['churn'],
                   lam_fires=float(np.mean(fires_b)),
                   A_mean=round(float(a.mean()), 3), A_p95=round(float(np.percentile(a, 95)), 3),
                   A_max=round(float(a.max()), 3), A_p_ge_arm=round(float((a >= price[bn]['dm']).mean()), 3),
                   B_mean=round(float(b.mean()), 3), B_p95=round(float(np.percentile(b, 95)), 3),
                   B_max=round(float(b.max()), 3), B_p_ge_arm=round(float((b >= price[bn]['dm']).mean()), 3),
                   grid=rows)
    print(f'  {bn:6s} arm {price[bn]["dm"]:+.3f}pp (k={k}) | A mean {a.mean():+.3f} '
          f'p95 {np.percentile(a,95):+.3f} max {a.max():+.3f} P(A>=arm) {ctl[bn]["A_p_ge_arm"]:.3f}')
    print(f'        B lam={lam_star} (churn {ctl[bn]["lam_churn"]}, fires {np.mean(fires_b):.1f}) '
          f'mean {b.mean():+.3f} p95 {np.percentile(b,95):+.3f} max {b.max():+.3f} '
          f'P(B>=arm) {ctl[bn]["B_p_ge_arm"]:.3f}')
    print(f'        grid {[(r["lam"], r["churn"], r["fires"]) for r in rows]}')

print('\n=== permutation: same fire count, random lists+alt, P(rescues >= observed) ===')
perm = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    k = price[bn]['fires']; obs = price[bn]['resc']
    rng = np.random.default_rng(555); qs = [q for q in L if len(L[q]) > 1]; ge = 0; draws = 4000
    for _ in range(draws):
        pick = rng.choice(len(qs), size=min(k, len(qs)), replace=False)
        r = 0
        for pi in pick:
            q = qs[int(pi)]; ks = L[q]
            j = int(rng.integers(1, min(5, len(ks) - 1) + 1))
            r += (T.get(q) == ks[j])
        ge += (r >= obs)
    perm[bn] = dict(obs_resc=obs, k=k, p=round(ge / draws, 3))
    print(f'  {bn:6s} observed {obs}/{k} rescues; random reaches that in {ge/draws:.3f} of draws')

json.dump(dict(price=price, rot=rot, fires=fires_all, split=split, controls=ctl, perm=perm),
          open(os.path.join(W, 'r14p_final.json'), 'w'), indent=1)
print('\nsaved work/r14p_final.json')
