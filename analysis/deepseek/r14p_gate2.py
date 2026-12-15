"""R14 plant gate 2: fixed panel keying, variant grid, 200-seed 50/50, jitter controls A+B."""
import pandas as pd, numpy as np, os, json, pickle, hashlib
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
RNG = np.random.default_rng(20261209)

npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                      columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms', 'n_references', 'np_pathway', 'np_superclass'])
low = npd.kingdoms.fillna('').str.lower()
hask = low.str.len() > 0
arch = hask & low.str.contains('archaeplastida')
nonp = hask & ~low.str.contains('archaeplastida') & low.str.contains('fungi|metazoa|bacteria')
plant = set(npd.scorer_key[arch])
nonplant = set(npd.scorer_key[nonp]) - plant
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

def lists_panel():
    mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet')); mc['molecule'] = mc['molecule'].astype(str)
    out = {}
    for (sc, mol), gg in mc.groupby(['scenario', 'molecule']):
        ks = []
        for k in gg.sort_values('rank').candidate_key:
            if k not in ks: ks.append(k)
        out[mol] = ks
    return out

def truth_map(csv):
    d = pd.read_csv(os.path.join(W, csv))
    return {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in d.itertuples()}

v69 = pd.read_csv(os.path.join(W, 'r14p_v69_anat.csv'))
n209 = pd.read_csv(os.path.join(W, 'r14p_np209_anat.csv'))
coco = pd.read_csv(os.path.join(W, 'r14p_coco36_anat.csv'))
pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
benches = {'v69': (lists_v69(), truth_map('r14p_v69_anat.csv')),
           'np209': (lists_rows('web1208_np_scores.pkl'), truth_map('r14p_np209_anat.csv')),
           'coco36': (lists_rows('web1208_coco_scores.pkl'), truth_map('r14p_coco36_anat.csv'))}
pl = lists_panel()
for sc, gg in pan.groupby('scenario'):
    benches['panel/' + sc] = (dict(pl), {(sc, r.qk): (r.truth if isinstance(r.truth, str) else None) for r in gg.itertuples()})

def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))

def lead_ok_nonplant(l):
    return cls(l) == 'nonplant'
def lead_ok_weak(l):
    return cls(l) == 'nonplant' and NORG.get(l, 0) <= 1
ALT = lambda a: cls(a) == 'plant'

def rule(L, maxalt=5, leaf=lead_ok_nonplant, alt=ALT):
    out, fires = {}, []
    for q, ks in L.items():
        cand = [i for i in range(1, min(maxalt, len(ks))) if alt(ks[i])]
        if ks and leaf(ks[0]) and cand:
            j = cand[0]
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = ks
    return out, fires

def stats(L, T, new, fires):
    b, m = mrr(L, T), mrr(new, T)
    resc = sum(1 for q, j, a, c in fires if T.get(q) == c)
    brk = sum(1 for q, j, a, c in fires if T.get(q) == a)
    return dict(fires=len(fires), resc=resc, brk=brk, base=round(b, 4), new=round(m, 4), dm=round((m - b) * 100, 2))

GRID = {
    'A  lead=nonplant, alt 2-5': dict(leaf=lead_ok_nonplant),
    'A2 lead=nonplant, alt=2': dict(maxalt=3, leaf=lead_ok_nonplant),
    'A3 lead=nonplant, alt=3': dict(maxalt=4, leaf=lead_ok_nonplant),
    'A4 lead nonplant norg<=1': dict(leaf=lead_ok_weak),
    'A4b A4 + alt refs>=2': dict(leaf=lead_ok_weak),
}
def run_grid(name, L, T):
    kw = dict(GRID[name])
    if name.endswith('alt refs>=2'):
        kw['alt'] = lambda a: cls(a) == 'plant' and NREF.get(a, 0) >= 2
    new, fires = rule(L, **kw)
    return stats(L, T, new, fires), new, fires

print('=== full-bench price (NP-knowledge-table sets) ===')
price = {}
for name in GRID:
    price[name] = {}
    for bn, (L, T) in benches.items():
        s, _, _ = run_grid(name, L, T)
        price[name][bn] = s
        print(f'  {name:28s} {bn:36s} fires {s["fires"]:3d} resc {s["resc"]:3d} brk {s["brk"]:3d} '
              f'{s["base"]:.4f}->{s["new"]:.4f} {s["dm"]:+.2f}pp')
json.dump(price, open(os.path.join(W, 'r14p_price_gate2.json'), 'w'), indent=1)

print('\n=== fire detail (A4) ===')
for bn, (L, T) in benches.items():
    s, _, fires = run_grid('A4 lead nonplant norg<=1', L, T)
    for q, j, a, c in fires:
        print(f'  {bn:14s} {q} alt_rank {j} lead {a}(norg={NORG.get(a)},refs={NREF.get(a)}) '
              f'alt {c}(refs={NREF.get(c)}) truth={T.get(q)} resc={T.get(q)==c} brk={T.get(q)==a}')
