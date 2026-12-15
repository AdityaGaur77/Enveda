"""BR_GATE part 2: score the p524 stage chain and the r2b swap on the 12 real
visible lists (data/test.parquet rows are train copies -> truth known).

Truth: work/vis_truth.csv (InChIKey14). Key: plain and tau-canonical InChIKey14.
Output: analysis/deepseek/brg/vis_chain.json + printed table.
"""
import json, os, glob, pickle
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

R = os.path.abspath('.')
KC = os.path.join(R, 'analysis/deepseek/brg/keycache.json')
cache = json.load(open(KC)) if os.path.exists(KC) else {}
_te = rdMolStandardize.TautomerEnumerator()

def k14(s, tau=False):
    ck = ('T' if tau else 'P') + s
    if ck in cache:
        return cache[ck]
    try:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            v = None
        else:
            if tau:
                m = _te.Canonicalize(m)
            v = Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        v = None
    cache[ck] = v
    return v

truth = pd.read_csv(os.path.join(R, 'work/vis_truth.csv'))
TMAP = dict(zip(truth.molecule_id, truth.inchikey14))
TMAP_T = {m: k14(s, True) for m, s in zip(truth.molecule_id, truth.inchikey14)} if False else None

def load(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {str(m): [t for t in x.split(';') if t] for m, x in zip(d.molecule_id, d.smiles)}

def score(lists, tau=False):
    rk = {}
    for m, L in lists.items():
        t = TMAP.get(m)
        if t is None:
            rk[m] = 0; continue
        r = 0
        for i, s in enumerate(L[:25]):
            k = k14(s, tau)
            if k is not None and k == t:
                r = i + 1; break
        rk[m] = r
    return rk

def mrr(rk):
    v = np.array([1.0 / r if r > 0 else 0.0 for r in rk.values()])
    return float(v.mean())

files = []
for p in ['analysis/deepseek/p524_kaggle_out/' + f for f in (
        'submission_reference.csv', 'submission_pre_e180x.csv', 'submission_pre_aprior.csv',
        'submission_pre_npx.csv', 'submission_pre_npf.csv', 'submission_pre_fr325.csv',
        'submission_pre_apex_extlib.csv', 'submission_before_vt.csv', 'submission.csv')]:
    files.append(p)
for p in ['work/out_gnet/baseline_submission.csv', 'work/out_gnet/c2_real_dryrun.csv',
          'work/runlogs/p531s_sub/baseline_submission.csv']:
    if os.path.exists(p):
        files.append(p)

out = {}
rows = []
for p in files:
    if not os.path.exists(p):
        print('MISSING', p); continue
    L = load(p)
    lens = [len(v) for v in L.values()]
    real = [m for m, v in L.items() if len(v) >= 5]
    rkp = score(L, False)
    rkt = score(L, True)
    out[os.path.basename(p)] = dict(path=p, n_rows=len(L), n_real=len(real),
                                    len_hist=dict(pd.Series(lens).value_counts().head(6).astype(int)),
                                    mrr400_p=mrr(rkp), mrr400_t=mrr(rkt),
                                    ranks_p={m: rkp[m] for m in L}, ranks_t={m: rkt[m] for m in L})
    rows.append(dict(file=os.path.basename(p), n_real=len(real), mrr400=round(mrr(rkp), 5),
                     r1=sum(1 for r in rkp.values() if r == 1), r2=sum(1 for r in rkp.values() if r == 2),
                     absent=sum(1 for r in rkp.values() if r == 0)))
    # cleanup key cache periodically
    if len(cache) > 400000:
        json.dump(cache, open(KC, 'w'))

json.dump(cache, open(KC, 'w'))
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))
print()
json.dump(out, open(os.path.join(R, 'analysis/deepseek/brg/vis_chain.json'), 'w'))
print('saved vis_chain.json')
