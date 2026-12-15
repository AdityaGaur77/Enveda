"""Composition of the 250 enveda-np-examples structures under the shipped plant/nonplant sets."""
import pandas as pd, os, json
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
PANEL = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
kt = pd.read_parquet(os.path.join(W, 'r14_plant_keys.parquet'))
plant = set(kt.loc[kt.plant == 1, 'k']); nonplant = set(kt.loc[kt.nonplant == 1, 'k'])
mc = pd.read_parquet(os.path.join(PANEL, 'main_candidates.parquet'))
mc['molecule'] = mc['molecule'].astype(str)
g = mc[mc.scenario == 'reference_in_other_libraries'].groupby('molecule')
mols = sorted(g.groups)
cls = lambda k: 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')
c = pd.Series([cls(m) for m in mols]).value_counts().to_dict()
print('n', len(mols), c)
print({k: round(v / len(mols) * 100, 1) for k, v in c.items()})
weak = [m for m in mols if m in nonplant and int(kt.loc[kt.k == m, 'norg'].iloc[0]) <= 1]
print('weak nonplant truths:', len(weak), weak)
json.dump(dict(n=len(mols), counts=c), open(os.path.join(W, 'r14p_npex_comp.json'), 'w'), indent=1)
