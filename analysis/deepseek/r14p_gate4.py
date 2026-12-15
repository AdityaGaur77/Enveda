"""R14 plant gate 4: A5 (both-sides evidence guard), fire detail, split CI, score-jitter arm control."""
import pandas as pd, numpy as np, os, json, pickle
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'

npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                      columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms', 'n_references'])
low = npd.kingdoms.fillna('').str.lower(); hask = low.str.len() > 0
arch = hask & low.str.contains('archaeplastida')
nonp = hask & ~low.str.contains('archaeplastida') & low.str.contains('fungi|metazoa|bacteria')
plant = set(npd.scorer_key[arch]); nonplant = set(npd.scorer_key[nonp]) - plant
NORG = npd.set_index('scorer_key')['n_organisms'].to_dict()
NREF = npd.set_index('scorer_key')['n_references'].to_dict()
cls = lambda k: ('plant' if k in plant else ('nonplant' if k in nonplant else 'absent'))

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
pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
plsc = {}
for (sc, mol), gg in mc.groupby(['scenario', 'molecule']):
    ks = []
    for k in gg.sort_values('rank').candidate_key:
        if k not in ks: ks.append(k)
    plsc.setdefault(sc, {})[mol] = ks
for sc, gg in pan.groupby('scenario'):
    benches['panel/' + sc] = (plsc[sc], {r.qk: (str(r.truth) if isinstance(r.truth, str) else None) for r in gg.itertuples()})

def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))

def rule(L, lead_ok, alt_ok, maxalt=5):
    out, fires = {}, []
    for q, ks in L.items():
        cand = [i for i in range(1, min(maxalt, len(ks))) if alt_ok(ks[i])]
        if ks and lead_ok(ks[0]) and cand:
            j = cand[0]
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = ks
    return out, fires

LEAD = lambda l: cls(l) == 'nonplant' and NORG.get(l, 0) <= 1
ALT = lambda a: cls(a) == 'plant'
ALT2 = lambda a: cls(a) == 'plant' and NORG.get(a, 0) >= 2

def st(L, T, lead_ok, alt_ok, maxalt=5):
    b = mrr(L, T); new, fires = rule(L, lead_ok, alt_ok, maxalt); m = mrr(new, T)
    return dict(n=len(L), fires=len(fires), resc=sum(1 for q, j, a, c in fires if T.get(q) == c),
                brk=sum(1 for q, j, a, c in fires if T.get(q) == a),
                base=round(b, 4), new=round(m, 4), dm=round((m - b) * 100, 3)), fires

print('=== A4 vs A5 (alt needs >=2 organism records) ===')
res = {}
for name, (lo, ao) in {'A4': (LEAD, ALT), 'A5': (LEAD, ALT2), 'A5r2': (LEAD, ALT2)}.items():
    ma = 3 if name.endswith('r2') else 5
    res[name] = {}
    for bn, (L, T) in benches.items():
        s, _ = st(L, T, lo, ao, ma)
        res[name][bn] = s
        print(f'  {name:5s} {bn:38s} fires {s["fires"]:2d} resc {s["resc"]:2d} brk {s["brk"]:2d} '
              f'{s["base"]:.4f}->{s["new"]:.4f} {s["dm"]:+.2f}pp')
json.dump(res, open(os.path.join(W, 'r14p_price_a5.json'), 'w'), indent=1)

print('\n=== A5 fire detail ===')
for bn, (L, T) in benches.items():
    s, fires = st(L, T, LEAD, ALT2)
    for q, j, a, c in fires:
        print(f'  {bn:34s} {q} j={j} lead {a}(cls={cls(a)},norg={NORG.get(a)},refs={NREF.get(a)}) '
              f'alt {c}(norg={NORG.get(c)},refs={NREF.get(c)}) truth={T.get(q)} resc={T.get(q)==c} brk={T.get(q)==a}')

print('\n=== A5 200-seed 50/50 (rule fixed, no grid) ===')
split = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    qs = sorted(L); vals = []; fires_t = []
    for seed in range(200):
        rs = np.random.default_rng(seed)
        test = {q: L[q] for q in qs if rs.integers(0, 2) == 0}
        Tt = {q: T[q] for q in test}
        s, _ = st(test, Tt, LEAD, ALT2)
        vals.append(s['dm'] / 100.0); fires_t.append(s['fires'])
    v = np.array(vals)
    split[bn] = dict(mean=float(v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                     p_pos=float((v > 0).mean()), mean_fires=float(np.mean(fires_t)),
                     uniq=sorted(set(np.round(v * 100, 3).tolist()))[:6])
    print(f'  {bn:6s} mean {v.mean()*100:+.3f}pp  CI5-95 [{np.percentile(v,5)*100:+.3f},{np.percentile(v,95)*100:+.3f}]  '
          f'P(>0) {float((v>0).mean()):.2f}  test fires {np.mean(fires_t):.1f}  values {split[bn]["uniq"]}')

print('\n=== jitter-arm control: score jitter (rank pseudo-score), lam fit-selected on fit half, 200 draws ===')
LAM = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
def rejitter(L, lam, rng):
    out = {}
    for q, ks in L.items():
        n = min(5, len(ks))
        if n < 2: out[q] = list(ks); continue
        s = -np.arange(n, dtype=float)
        s = s + lam * float(np.std(s)) * rng.normal(size=n)
        order = np.argsort(-s, kind='stable')
        out[q] = [ks[i] for i in order] + list(ks[n:])
    return out
ctl = {}
for bn in ('v69', 'np209'):
    L, T = benches[bn]
    qs = sorted(L)
    # fit-half lambda selection, then test-half evaluation, 200 seeds x 1 draw each
    gains, lams = [], []
    for seed in range(200):
        rs = np.random.default_rng(3000 + seed)
        fit = {q: L[q] for q in qs if rs.integers(0, 2) == 0}
        test = {q: L[q] for q in qs if q not in fit}
        Tf = {q: T[q] for q in fit}; Tt = {q: T[q] for q in test}
        best, bd = None, -9e9
        for lam in LAM:
            d = np.mean([mrr(rejitter(fit, lam, rs), Tf) - mrr(fit, Tf) for _ in range(8)])
            if d > bd: best, bd = lam, d
        gains.append(mrr(rejitter(test, best, rs), Tt) - mrr(test, Tt)); lams.append(best)
    g = np.array(gains)
    ctl[bn] = dict(mean=float(g.mean()), p95=float(np.percentile(g, 95)), max=float(g.max()),
                   lam_mode=int(pd.Series(lams).mode()[0]))
    print(f'  {bn:6s} jitter-arm mean {g.mean()*100:+.3f}pp  p95 {np.percentile(g,95)*100:+.3f}pp  max {g.max()*100:+.3f}pp  lam {pd.Series(lams).value_counts().head(2).to_dict()}')
json.dump(dict(a4a5=res, split=split, jitter=ctl), open(os.path.join(W, 'r14p_gate4.json'), 'w'), indent=1)
print('\nsaved work/r14p_gate4.json')
