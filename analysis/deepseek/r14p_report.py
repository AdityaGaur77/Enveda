"""R14 plant: final report table - opportunity counts, guard effects, composition, decision record."""
import pandas as pd, numpy as np, os, json, pickle
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
NPEX = r'C:\Users\adity\Downloads\Enveda\ext'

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

def mrr(L, T):
    v = 0.0
    for q, ks in L.items():
        t = T.get(q)
        if t and t in ks[:25]:
            v += 1.0 / (ks.index(t) + 1)
    return v / max(1, len(L))

def run(L, T, maxalt, weak):
    out, fires = {}, []
    for q, ks in L.items():
        cand = next((i for i in range(1, min(maxalt, len(ks))) if cls(ks[i]) == 'plant'), None)
        lead = ks[0] if ks else None
        ok = cls(lead) == 'nonplant' and (not weak or NORG.get(lead, 0) <= 1)
        if ok and cand is not None:
            j = cand
            out[q] = [ks[j]] + [ks[0]] + ks[1:j] + ks[j + 1:]
            fires.append((q, j, ks[0], ks[j]))
        else:
            out[q] = list(ks)
    b, m = mrr(L, T), mrr(out, T)
    return dict(n=len(L), fires=len(fires),
                resc=sum(T.get(q) == c for q, j, a, c in fires),
                brk=sum(T.get(q) == a for q, j, a, c in fires),
                dm=round((m - b) * 100, 3)), fires

V = {'raw  lead=nonplant            ': (5, False),
     'A2   + alt at rank 2 only      ': (3, False),
     'A4   + lead n_org<=1 (SHIPPED) ': (5, True),
     'A4r2 + both guards             ': (3, True)}

tab = {}
print('=== opportunity / guard effect, per bench ===')
for bn, (L, T) in benches.items():
    tab[bn] = {}
    line = f'  {bn:38s} n={len(L):3d}'
    for name, (ma, weak) in V.items():
        s, _ = run(L, T, ma, weak)
        tab[bn][name.strip()] = s
        line += f' | {name.split()[0]}: f{s["fires"]:2d} r{s["resc"]} b{s["brk"]} {s["dm"]:+.2f}'
    print(line)
json.dump(tab, open(os.path.join(W, 'r14p_report_tab.json'), 'w'), indent=1)

print('\n=== composition of enveda-np-examples (250 unique truths) ===')
import glob
cands = glob.glob(os.path.join(NPEX, '*np*example*', '*.csv')) + glob.glob(os.path.join(NPEX, '*np*example*', '*.parquet'))
print('files', [os.path.basename(c) for c in cands][:6])
keys = []
for c in cands:
    try:
        d = pd.read_csv(c) if c.endswith('.csv') else pd.read_parquet(c)
    except Exception:
        continue
    col = next((x for x in d.columns if 'smiles' in x.lower()), None)
    if col is None: continue
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    for smi in d[col].dropna().astype(str):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            keys.append(Chem.MolToInchiKey(m)[:14])
keys = list(dict.fromkeys(keys))
cc = pd.Series([cls(k) for k in keys]).value_counts().to_dict()
print(len(keys), cc, {k: round(v / len(keys) * 100, 1) for k, v in cc.items()})
json.dump(dict(n=len(keys), counts=cc), open(os.path.join(W, 'r14p_npex_comp.json'), 'w'), indent=1)
