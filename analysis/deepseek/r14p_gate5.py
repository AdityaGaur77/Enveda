"""R14 plant: price A4 with the exact key construction the shipped cell uses (ik14 and scorer_key both mapped)."""
import pandas as pd, numpy as np, os, json, pickle
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'

npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                      columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms'])
low = npd.kingdoms.fillna('').str.lower()
hask = low.str.len() > 0
arch = hask & low.str.contains('archaeplastida')
oth = hask & ~low.str.contains('archaeplastida') & low.str.contains('fungi|metazoa|bacteria')
kA = npd.loc[arch, 'ik14'].dropna().astype(str)
kA2 = npd.loc[arch, 'scorer_key'].dropna().astype(str)
kN = pd.concat([npd.loc[oth & ~arch, 'ik14'], npd.loc[oth & ~arch, 'scorer_key']]).dropna().astype(str)
plant = set(kA) | set(kA2)
nonplant = set(kN) - plant
# weak: n_org<=1 per key (max over rows for a key, conservative)
w = npd.loc[oth & ~arch].assign(k=npd.loc[oth & ~arch, 'scorer_key'].fillna(npd.loc[oth & ~arch, 'ik14']))
norg_by_key = w.groupby('k')['n_organisms'].max().to_dict()
NORG = norg_by_key
cls = lambda k: ('plant' if k in plant else ('nonplant' if k in nonplant else 'absent'))
WEAK = lambda l: cls(l) == 'nonplant' and NORG.get(l, 0) <= 1
print('union sets: plant', len(plant), 'nonplant', len(nonplant))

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
    benches['panel/' + sc] = (plsc[sc], {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in gg.itertuples()})

def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))

def rule(L, leaf, maxalt=5):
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

print('\n=== A4 with cell key construction ===')
res = {}
for bn, (L, T) in benches.items():
    s, fires = st(L, T)
    res[bn] = s
    print(f'  {bn:38s} n {s["n"]:3d} fires {s["fires"]:2d} resc {s["resc"]:2d} brk {s["brk"]:2d} '
          f'{s["base"]:.4f}->{s["new"]:.4f} {s["dm"]:+.3f}pp')
json.dump(res, open(os.path.join(W, 'r14p_price_cellkeys.json'), 'w'), indent=1)
