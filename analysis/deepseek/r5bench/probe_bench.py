import json, os
import numpy as np

R = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(R, 'work', 'r1bench')

d = json.load(open(os.path.join(B, 'bench_npc.json'), encoding='utf-8'))
print('n molecules:', len(d))
m0 = d[0]
print('keys:', sorted(m0.keys()))
truth_first = sum(1 for m in d if m['cands'][0].get('truth'))
truth_pos = {}
n_cands = []
same_formula = 0
for m in d:
    n_cands.append(len(m['cands']))
    for i, c in enumerate(m['cands']):
        if c.get('truth'):
            truth_pos[i] = truth_pos.get(i, 0) + 1
print('truth at index0:', truth_first, 'of', len(d))
print('truth index histogram (top8):', sorted(truth_pos.items())[:8])
print('cands: min/med/max:', min(n_cands), int(np.median(n_cands)), max(n_cands))
print('spectra per mol:', min(len(m['spectra']) for m in d), int(np.median([len(m['spectra']) for m in d])), max(len(m['spectra']) for m in d))
# formula of truth vs cands
import sys
sys.path.insert(0, R)
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
fc = {}
def form(s):
    if s not in fc:
        try:
            mm = Chem.MolFromSmiles(s)
            fc[s] = rdMolDescriptors.CalcMolFormula(mm) if mm is not None else None
        except Exception:
            fc[s] = None
    return fc[s]
same = tot = 0
for m in d[:400]:
    t = next(c['smiles'] for c in m['cands'] if c.get('truth'))
    ft = form(t)
    for c in m['cands'][1:]:
        tot += 1
        if form(c['smiles']) == ft:
            same += 1
print('same-formula rivals (first 400 mols):', same, '/', tot)
# candidate src values
srcs = {}
for m in d:
    for c in m['cands']:
        srcs[c.get('src')] = srcs.get(c.get('src'), 0) + 1
print('src counts:', srcs)
# spectra fields
sp0 = m0['spectra'][0]
print('spectra keys:', sorted(sp0.keys()))
print('adducts:', sorted({s.get('adduct') for m in d[:200] for s in m['spectra']}))
print('modes:', sorted({s.get('mode') for m in d[:200] for s in m['spectra']}))
print('ce_ev sample:', sp0.get('ce_ev'), 'instrument:', sp0.get('instrument'))
# lib field
print('lib values:', sorted({m.get('lib') for m in d}))
print('mass range:', min(m['mass'] for m in d), max(m['mass'] for m in d))
