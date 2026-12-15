import json, os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
R = os.path.abspath('.')
cache = json.load(open('analysis/deepseek/brg/keycache.json'))
def k14(s):
    v = cache.get('P' + s)
    if v is None and ('P' + s) not in cache:
        try:
            m = Chem.MolFromSmiles(s)
            v = Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            v = None
        cache['P' + s] = v
    return v
truth = pd.read_csv('work/vis_truth.csv'); TM = dict(zip(truth.molecule_id, truth.inchikey14))
def load(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {str(m): [t for t in x.split(';') if t] for m, x in zip(d.molecule_id, d.smiles)}
files = ['analysis/deepseek/p524_kaggle_out/' + f for f in (
    'submission_reference.csv','submission_pre_e180x.csv','submission_pre_aprior.csv',
    'submission_pre_npx.csv','submission_pre_npf.csv','submission_pre_fr325.csv',
    'submission_pre_apex_extlib.csv','submission_before_vt.csv','submission.csv')]
Ls = {os.path.basename(p): load(p) for p in files}
Ls['c2_real_dryrun.csv'] = load('work/out_gnet/c2_real_dryrun.csv')
Ls['baseline_submission.csv'] = load('work/out_gnet/baseline_submission.csv')
real = [m for m, v in Ls['submission_reference.csv'].items() if len(v) >= 5]
print('real lists', len(real))
rows = []
for m in real:
    t = TM[m]; r = {'mid': m, 'truth': t}
    for name, L in Ls.items():
        lst = L.get(m, [])
        rk = 0
        for i, s in enumerate(lst[:25]):
            if k14(s) == t: rk = i + 1; break
        r[name[:12]] = rk
        if name == 'submission_reference.csv': r['n25'] = len(lst[:25])
        if name == 'submission.csv': r['n25_final'] = len(lst[:25])
    rows.append(r)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))
print()
# what the VT stage wrote for one list
m0 = real[0]
print('molecule', m0, 'truth', TM[m0])
for name in ('submission_pre_apex_extlib.csv','submission_before_vt.csv','submission.csv','c2_real_dryrun.csv'):
    L = Ls[name][m0]
    print('---', name, 'len', len(L))
    print('  ', ' | '.join(s[:38] for s in L[:6]))
