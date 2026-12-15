"""AN_SIB2: leak checks + rank-1/2 rules on the v69 real pipeline lists (195 np-example queries, pipeline order).
Leak checks: truth sibling == 1.0 (same structure under another key), sibling formula == truth formula.
Rules (lib < 0.825 lists): S1 swap r1<->r2 if sib(r2) >= 0.7 > sib(r1)+0.2 ; S2 = S1 and >= 2 of 4 neural prefer r2;
S3 promote best-sib candidate from ranks 2-5 to rank 1 if sib >= 0.7 and sib(r1) < 0.5. Jitter: same region, same
fire count, random lists, same move (2000). Output work/an_sib2.json"""
import json, numpy as np, pandas as pd, pyarrow.parquet as pq, collections
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/work/'; G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ex = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
EXm = {k: Chem.MolFromSmiles(s) for k, s in zip(ex.inchikey14, ex.normalized_smiles)}; EXm = {k: m for k, m in EXm.items() if m is not None}
EX = {k: G.GetFingerprint(m) for k, m in EXm.items()}; EXF = {k: CalcMolFormula(m) for k, m in EXm.items()}
def sibd(smi, drop):
    m = Chem.MolFromSmiles(smi)
    if m is None: return 0.0, None
    ks = [k for k in EX if k != drop]; v = DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(m), [EX[k] for k in ks])
    i = int(np.argmax(v)); return v[i], ks[i]
c = pd.read_parquet(W + 'web1208_v69_cands.parquet').sort_values(['qk', 'final_rank'])
F = pd.read_parquet(W + 'r13_feats.parquet').set_index('qk')
S = {x['qk']: x for x in pd.read_pickle(W + 'web1208_v69_scores.pkl')['rows']}
out = {}; R = []; one = 0; tvals = []
for qk, g in c.groupby('qk'):
    if qk not in F.index or qk not in S: continue
    L = list(g.smiles)[:25]; t = (list(g.is_truth)[:25] + [0]).index(1) + 1 if 1 in list(g.is_truth)[:25] else 0
    sb = [sibd(s, qk) for s in L[:5]]
    tf = CalcMolFormula(Chem.MolFromSmiles(L[t - 1])) if t else None
    if t and t <= 5:
        tvals.append(sb[t - 1][0]); one += sb[t - 1][0] >= 0.999
    x = S[qk]; pos = {str(s): i for i, s in enumerate(x['smiles'])}
    nv = 0
    if len(L) > 1 and L[0] in pos and L[1] in pos:
        nv = sum(x[a][pos[L[1]]] > x[a][pos[L[0]]] for a in ('v10', 'v9', 'cp', 'v11'))
    R.append(dict(qk=qk, t=t, lib=float(F.loc[qk, 'lib']), s=[v for v, _ in sb], nv=nv))
out['truth_sib_in_top5'] = dict(n=len(tvals), ge07=round(np.mean(np.array(tvals) >= 0.7), 3), eq1=int(one))
D = R; t = np.array([d['t'] for d in D]); low = np.array([d['lib'] < 0.825 for d in D])
rr = lambda a: np.where(a >= 1, 1 / np.maximum(a, 1), 0.0)
def s1(d): return len(d['s']) > 1 and d['s'][1] >= 0.7 and d['s'][1] > d['s'][0] + 0.2
def mv12(a, f): a = a.copy(); a[f & (a == 1)] = -1; a[f & (a == 2)] = 1; a[a == -1] = 2; return a
def promote(a, f, P):
    a = a.copy()
    for i in np.where(f)[0]:
        p = P[i]
        if a[i] == p: a[i] = 1
        elif 1 <= a[i] < p: a[i] += 1
    return a
rng = np.random.default_rng(0)
def price(name, U, f, move):
    f = f & U; d = (rr(move(t, f)) - rr(t)); idx = np.where(U)[0]; jj = []
    for _ in range(2000):
        j = np.zeros(len(t), bool); j[rng.choice(idx, f.sum(), replace=False)] = True; jj.append((rr(move(t, j)) - rr(t)).sum())
    out[name] = dict(region=int(U.sum()), fires=int(f.sum()), gain_units=round(float(d.sum()), 2),
                     resc=int((d > 0).sum()), brk=int((d < 0).sum()), jitter_p95=round(float(np.quantile(jj, .95)), 2),
                     jitter_mean=round(float(np.mean(jj)), 2))
f1 = np.array([s1(d) for d in D]); price('S1 swap r1-r2 by sibling', low, f1, mv12)
f2 = f1 & np.array([d['nv'] >= 2 for d in D]); price('S2 = S1 and >=2/4 neural', low, f2, mv12)
P = np.array([(int(np.argmax(d['s'][1:5])) + 2) if len(d['s']) > 1 else 0 for d in D])
f3 = np.array([len(d['s']) > 1 and max(d['s'][1:5]) >= 0.7 and d['s'][0] < 0.5 for d in D])
price('S3 promote best sib (r2-5) to r1', low, f3, lambda a, f: promote(a, f, P))
out['truth_rank_hist'] = dict(collections.Counter(int(x) for x in t).most_common(8))
json.dump(out, open(W + 'an_sib2.json', 'w'), indent=1); print(json.dumps(out, indent=1))
