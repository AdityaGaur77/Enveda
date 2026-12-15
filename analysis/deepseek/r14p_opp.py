"""R14 plant: report numbers - opportunity, raw-variant break, fire rate per 400."""
import pandas as pd, numpy as np, os, json, pickle
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'

kt = pd.read_parquet(os.path.join(W, 'r14_plant_keys.parquet'))
plant = set(kt.loc[kt.plant == 1, 'k'])
nonplant = set(kt.loc[kt.nonplant == 1, 'k'])
NORG = dict(zip(kt.k, kt.norg.astype(int)))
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
    n = len(L)
    lead_np = sum(cls(ks[0]) == 'nonplant' for ks in L.values() if ks)
    lead_weak = sum(cls(ks[0]) == 'nonplant' and NORG.get(ks[0], 0) <= 1 for ks in L.values() if ks)
    opp = sum(cls(ks[0]) == 'nonplant' and any(cls(k) == 'plant' for k in ks[1:5]) for ks in L.values() if ks)
    fire = sum(cls(ks[0]) == 'nonplant' and NORG.get(ks[0], 0) <= 1
               and any(cls(k) == 'plant' for k in ks[1:5]) for ks in L.values() if ks)
    out[bn] = dict(n=n, lead_nonplant=lead_np, lead_weak=lead_weak, opportunity=opp, fire_A4=fire,
                   per400_fire=round(fire / n * 400, 1), per400_opp=round(opp / n * 400, 1))
    print(f'  {bn:38s} n {n:3d} lead_nonplant {lead_np:3d} lead_weak {lead_weak:3d} '
          f'opp {opp:3d} ({opp/n*400:5.1f}/400)  A4 fires {fire:2d} ({fire/n*400:5.1f}/400)')

# raw variant (no n_org guard) fires: the v69 break
print('\n=== raw (no n_org guard) v69 fires ===')
L, T = benches['v69']
for q, ks in L.items():
    if not ks or cls(ks[0]) != 'nonplant': continue
    j = next((i for i in range(1, 5) if cls(ks[i]) == 'plant'), None)
    if j is None: continue
    t = T.get(q)
    print(f'  {q} alt@{j+1} lead {ks[0]} norg {NORG.get(ks[0])} alt {ks[j]} truth {t} '
          f'brk={t == ks[0]} resc={t == ks[j]}')
json.dump(out, open(os.path.join(W, 'r14p_opp.json'), 'w'), indent=1)
print('\nsaved work/r14p_opp.json')
