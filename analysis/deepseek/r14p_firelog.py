"""R14 plant: fire detail for the report + end-to-end check that the shipped cell function reproduces the
priced A4 result on the real benches (same key table, same swap code)."""
import importlib.util, os, sys, json
import pandas as pd, numpy as np, pickle

W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
CELL = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r14_plant_cell.py'

spec = importlib.util.spec_from_file_location('cell', CELL)
cell = importlib.util.module_from_spec(spec)
sys.modules['cell'] = cell
spec.loader.exec_module(cell)

keys = pd.read_parquet(os.path.join(W, 'r14_plant_keys.parquet'))
plant = set(keys.loc[keys.plant == 1, 'k'])
nonplant = set(keys.loc[keys.nonplant == 1, 'k'])
norg = dict(zip(keys.k, keys.norg.astype(int)))
cls = lambda k: ('plant' if k in plant else ('nonplant' if k in nonplant else 'absent'))

def lists_v69():
    c = pd.read_parquet(os.path.join(W, 'web1208_v69_cands.parquet'))
    return {q: gg.sort_values('final_rank').skey.tolist() for q, gg in c.groupby('qk')}

def lists_rows(name):
    s = pickle.load(open(os.path.join(W, name), 'rb')); out = {}
    for row in s['rows']:
        ks = []
        for x in row['keys']:
            ks = ks if x in ks else ks + [x]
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
        ks = ks if k in ks else ks + [k]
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

print('=== shipped-cell function pl_swap() replayed on the real benches ===')
rep = {}
for bn, (L, T) in benches.items():
    out, fires, changed = {}, [], 0
    for q, ks in L.items():
        nk = [k for k in ks]                      # bench keys are already InChIKey14
        new = cell.pl_swap(nk, nk, plant, nonplant, norg)
        out[q] = new
        if new != list(nk):
            changed += 1
            j = nk.index(new[0])
            fires.append((q, j, nk[0], new[0]))
    b, m = mrr(L, T), mrr(out, T)
    resc = sum(T.get(q) == c for q, j, a, c in fires)
    brk = sum(T.get(q) == a for q, j, a, c in fires)
    nb = sum(sorted(out[q]) != sorted(L[q]) for q in L)
    rep[bn] = dict(n=len(L), fires=changed, resc=resc, brk=brk, base=round(b, 4),
                   new=round(m, 4), dm=round((m - b) * 100, 3), multiset_bad=nb)
    print(f'  {bn:38s} n {len(L):3d} fires {changed:2d} resc {resc:2d} brk {brk:2d} '
          f'{b:.4f}->{m:.4f} {(m-b)*100:+.3f}pp  multiset_bad {nb}')
    for q, j, a, c in fires:
        print(f'      fire {q} alt_rank {j+1} lead {a} cls={cls(a)} norg={norg.get(a)} '
              f'alt {c} norg={norg.get(c)} truth={T.get(q)} '
              f'{"RESCUE" if T.get(q)==c else ("BREAK" if T.get(q)==a else "no-change")} '
              f'class_was_plant_top1={cls(T.get(q))}')

json.dump(rep, open(os.path.join(W, 'r14p_cell_replay.json'), 'w'), indent=1)
print('\nsaved work/r14p_cell_replay.json')

print('\n=== spread of weak-nonplant leaders with a plant in the top-5 (opportunity size) ===')
for bn, (L, T) in benches.items():
    n = sum(1 for q, ks in L.items() if len(ks) > 1 and ks[0] in nonplant
            and norg.get(ks[0], 0) <= 1 and any(k in plant for k in ks[1:5]))
    print(f'  {bn:38s} {n:3d} / {len(L):3d} lists  ({n/len(L)*100:.1f}%)')
