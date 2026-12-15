import pickle, hashlib
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
W = Path('analysis/deepseek/work')
ROOT = Path('.')
clean = pd.read_parquet(W / 'r5_clean150.parquet')
print('clean cols', list(clean.columns), len(clean))
print(clean.head(3).to_string()[:600])
hold = set((ROOT / 'research/r1213/ft/hold_keys.txt').read_text().split())
keys = set(clean.key.astype(str)) & hold
print('hold&clean', len(keys))
rows = {str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_300.pkl','rb'))['rows'] if str(r['qk']) in keys}
rows.update({str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_1000.pkl','rb'))['rows'] if str(r['qk']) in keys})
print('rows', len(rows))
sp = pd.read_parquet(W / 'r5_spectra.parquet')
sp = sp[sp.key.astype(str).isin(keys)]
g = sp.groupby(sp.key.astype(str))
mh = {k: bool(x.adduct.astype(str).eq('[M+H]+').any()) for k, x in g}
pol = {k: set(x.pol.astype(str).str.lower()) for k, x in g}
print('has mh', sum(mh.values()), 'no mh', len(keys) - sum(mh.values()))
truth = dict(zip(clean.key.astype(str), clean.truth_skey.astype(str)))
te = rdMolStandardize.TautomerEnumerator()
fc = {}
def formula(s):
    if s not in fc:
        m = Chem.MolFromSmiles(s)
        fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    return fc[s]
n_pool = [len(rows[k]['keys']) for k in keys]
print('pool sizes', min(n_pool), np.median(n_pool), max(n_pool))
# reach: top25 by san, rank1 fixed, formula groups within ranks 2-25
def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return (v - m) / s if s > 0 else np.zeros(len(v))
reach = 0; in_grp = 0; truths_r2_25 = 0; truths_in_grp = 0; grp_lists = 0
sizes = Counter()
for k in sorted(keys):
    r = rows[k]
    order = np.argsort(-z(r['san']), kind='stable')[:25]
    smi = [str(r['smiles'][i]) for i in order]
    f = [formula(s) for s in smi]
    t = truth[k]
    tr = [str(r['keys'][i]) for i in order].index(t) + 1 if t in [str(r['keys'][i]) for i in order] else 0
    groups = {}
    for i in range(1, len(smi)):
        groups.setdefault(f[i], []).append(i)
    gl = {a: b for a, b in groups.items() if len(b) >= 2}
    if gl:
        grp_lists += 1
        reach += len(gl)
        sizes.update(len(b) for b in gl.values())
    if tr >= 2:
        truths_r2_25 += 1
        if tr and f[tr-1] in gl:
            truths_in_grp += 1
print('lists with >=2 formula group in r2-25:', grp_lists, '/', len(keys))
print('groups per list total', reach, 'size hist', dict(sizes))
print('truth at r2-25:', truths_r2_25, 'inside a >=2 group:', truths_in_grp)
