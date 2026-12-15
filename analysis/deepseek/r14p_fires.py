"""Dump A4 fire detail (exactly as the shipped parquet defines the sets) to work/r14p_fires.json."""
import pandas as pd, numpy as np, os, json, pickle
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'

kt = pd.read_parquet(os.path.join(W, 'r14_plant_keys.parquet'))
plant = set(kt.loc[kt.plant == 1, 'k'])
nonplant = set(kt.loc[kt.nonplant == 1, 'k'])
NORG = dict(zip(kt.k, kt.norg.astype(int)))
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
    return {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in d.itertuples()}

benches = {'v69': (lists_v69(), tmap('r14p_v69_anat.csv')),
           'np209': (lists_rows('web1208_np_scores.pkl'), tmap('r14p_np209_anat.csv')),
           'coco36': (lists_rows('web1208_coco_scores.pkl'), tmap('r14p_coco36_anat.csv'))}
mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet')); mc['molecule'] = mc['molecule'].astype(str)
pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
pan_tr = {r.qk: (r.truth if isinstance(r.truth, str) else None) for r in pan.itertuples()}
plsc = {}
for (sc, mol), gg in mc.groupby(['scenario', 'molecule']):
    ks = []
    for k in gg.sort_values('rank').candidate_key:
        if k not in ks: ks.append(k)
    plsc.setdefault(sc, {})[mol] = ks
for sc in pan.scenario.unique():
    benches['panel/' + sc] = (plsc[sc], pan_tr)

out = {}
for bn, (L, T) in benches.items():
    rows = []
    for q, ks in L.items():
        if not ks or not WEAK(ks[0]): continue
        j = next((i for i in range(1, min(5, len(ks))) if cls(ks[i]) == 'plant'), None)
        if j is None: continue
        t = T.get(q)
        rows.append(dict(qk=q, alt_rank=j + 1, lead=ks[0], lead_norg=NORG.get(ks[0], 0),
                         alt=ks[j], truth=t, truth_cls=cls(t) if t else None,
                         resc=(t == ks[j]), brk=(t == ks[0])))
    out[bn] = rows
    print(f'--- {bn}: {len(rows)} fires')
    for r in rows:
        print(f"  {r['qk']}  alt@rank{r['alt_rank']}  lead {r['lead']}(norg={r['lead_norg']})  "
              f"alt {r['alt']}  truth {r['truth']}({r['truth_cls']})  resc={r['resc']} brk={r['brk']}")
json.dump(out, open(os.path.join(W, 'r14p_fires.json'), 'w'), indent=1)
print('\nsaved work/r14p_fires.json')
