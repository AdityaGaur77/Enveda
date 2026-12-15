"""R14 plant: rebuild plant/nonplant sets from the NP knowledge table, re-count fires."""
import pandas as pd, numpy as np, os, json, pickle
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'

npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'),
                      columns=['ik14', 'scorer_key', 'kingdoms', 'n_organisms', 'in_lotus', 'np_pathway', 'np_superclass'])
print('np rows', len(npd), 'unique ik14', npd.ik14.nunique())
kd = npd.kingdoms.fillna('')
print('kingdom strings (top 12):')
print(kd.value_counts().head(12).to_string())

# collapsed kingdom flags per row
low = kd.str.lower()
has_arch = low.str.contains('archaeplastida')
has_fun = low.str.contains('fungi')
has_met = low.str.contains('metazoa')
has_bac = low.str.contains('bacteria')
other = kd.eq('')
npd = npd.assign(arch=has_arch & ~other, nonplant=(~has_arch) & ~other & (has_fun | has_met | has_bac))

# aggregate per key over all rows that carry this ik14 (rows are per-NP; a key can appear once)
g = npd.groupby('ik14').agg(arch=('arch', 'any'), nonplant=('nonplant', 'any'), norg=('n_organisms', 'max'),
                            path=('np_pathway', 'first'), sup=('np_superclass', 'first'))
plant = set(g.index[g.arch])
nonplant = set(g.index[g.nonplant & ~g.arch & ~g.arch])  # placeholder, fixed below
nonplant = set(g.index[g.nonplant & (~g.arch)])
print('keys in table', len(g), 'plant', len(plant), 'nonplant_only', len(nonplant))

npd.to_pickle(os.path.join(W, 'r14p_nptab.pkl'))

# --- fires on the benches with the new sets ---
def cls(k):
    if k is None: return 'absent'
    if k in plant: return 'plant'
    if k in nonplant: return 'nonplant'
    return 'absent'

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
    pb = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
    mc = pd.read_parquet(os.path.join(pb, 'main_candidates.parquet')); mc['molecule'] = mc['molecule'].astype(str)
    out = {}
    for (sc, mol), gg in mc.groupby(['scenario', 'molecule']):
        ks = []
        for k in gg.sort_values('rank').candidate_key:
            if k not in ks: ks.append(k)
        out[(sc, mol)] = ks
    return out

B = lambda d: {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in d.itertuples()}
v69 = pd.read_csv(os.path.join(W, 'r14p_v69_anat.csv')); n209 = pd.read_csv(os.path.join(W, 'r14p_np209_anat.csv'))
coco = pd.read_csv(os.path.join(W, 'r14p_coco36_anat.csv')); pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
benches = {'v69': (lists_v69(), B(v69)), 'np209': (lists_rows('web1208_np_scores.pkl'), B(n209)),
           'coco36': (lists_rows('web1208_coco_scores.pkl'), B(coco))}
pan_l = lists_panel()
for sc, gg in pan.groupby('scenario'):
    benches['panel/' + sc] = ({k[1]: v for k, v in pan_l.items() if k[0] == sc},
                              {(sc, r.qk): (r.truth if isinstance(r.truth, str) else None) for r in gg.itertuples()})

def mrr(lists, truths):
    v = []
    for q, ks in lists.items():
        t = truths.get(q)
        v.append(1.0 / (ks.index(t) + 1) if (t and t in ks[:25]) else 0.0)
    return float(np.mean(v))

def run(L, T, lead_ok, alt_ok, maxalt=5):
    out = {}; fires = []
    for q, ks in L.items():
        cand = [i for i in range(1, min(maxalt, len(ks))) if alt_ok(ks[i])]
        if ks and lead_ok(ks[0]) and cand:
            j = cand[0]
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j], T.get(q)))
        else:
            out[q] = ks
    base, new = mrr(L, T), mrr(out, T)
    resc = sum(1 for f in fires if f[4] == f[3]); brk = sum(1 for f in fires if f[4] == f[2])
    return dict(fires=len(fires), resc=resc, brk=brk, base=round(base, 4), new=round(new, 4),
                dm=round((new - base) * 100, 2)), fires

# guard variants: alt-side evidence
sup_plant_share = g.assign(pc=g.arch.astype(int)).groupby('sup').pc.mean().to_dict()
variants = {
    'A: lead=nonplant': (lambda l: cls(l) == 'nonplant', lambda a: cls(a) == 'plant'),
    'A2: A, alt rank2 only': (lambda l: cls(l) == 'nonplant', lambda a: cls(a) == 'plant'),
    'A3: A, alt sup plant-tip': (lambda l: cls(l) == 'nonplant',
                                lambda a: cls(a) == 'plant' and sup_plant_share.get(g.sup.get(a), 1.0) >= 0.5),
    'A4: A, lead norg<=1': (lambda l: cls(l) == 'nonplant' and g.norg.get(l, 0) <= 1, lambda a: cls(a) == 'plant'),
}
print('\n=== new-table classification, fires and MRR ===')
res = {}
for vn, (lo, ao) in variants.items():
    res[vn] = {}
    for bn, (L, T) in benches.items():
        ma = 3 if vn.startswith('A2') else 5
        r, _ = run(L, T, lo, ao, ma)
        res[vn][bn] = r
        print(f"  {vn:26s} {bn:36s} fires {r['fires']:3d} resc {r['resc']:3d} brk {r['brk']:3d} "
              f"{r['base']:.4f}->{r['new']:.4f} {r['dm']:+.2f}pp")
json.dump(res, open(os.path.join(W, 'r14p_price_newtable.json'), 'w'), indent=1)
