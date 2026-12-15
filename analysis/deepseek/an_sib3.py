"""AN_SIB3: sibling swap S1 on TOP of r2b. Drops exact-FP twins (sib>=0.999) as leak cases.
r2b fire = non-weak (pol!=pos) & has [M+H]+ & lib<0.825 & m4>0 (as research/r1210/r2/r2_nonweak.py).
Order: r2b swap first, then S1 on the new top-2 (sib of new r1 vs new r2). Halves = md5(qk)%2. Jitter as an_sib2."""
import json, hashlib, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/work/'; G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ex = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
EX = {k: G.GetFingerprint(Chem.MolFromSmiles(s)) for k, s in zip(ex.inchikey14, ex.normalized_smiles)}
def sib(smi, drop):
    m = Chem.MolFromSmiles(smi)
    if m is None: return 0.0
    ks = [k for k in EX if k != drop]; return max(DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(m), [EX[k] for k in ks]))
c = pd.read_parquet(W + 'web1208_v69_cands.parquet').sort_values(['qk', 'final_rank'])
F = pd.read_parquet(W + 'r13_fires.parquet').set_index('qk')
R = []
for qk, g in c.groupby('qk'):
    if qk not in F.index: continue
    L = list(g.smiles)[:25]; tr = list(g.is_truth)[:25]; t = tr.index(1) + 1 if 1 in tr else 0
    f = F.loc[qk]; r2b = (f.pol != 'pos') and f.has_mh == 1 and f.lib < 0.825 and f.m4 > 0
    s = [sib(x, qk) for x in L[:2]]
    if r2b: s = s[::-1]; t = {1: 2, 2: 1}.get(t, t)          # list after r2b
    R.append(dict(qk=qk, t=t, lib=float(f.lib), s1=s[0], s2=s[1] if len(s) > 1 else 0.0, r2b=r2b, pos=f.pol == 'pos',
                  twin=(t in (1, 2)) and s[t - 1] >= 0.999))
D = pd.DataFrame(R); t = D.t.values; rr = lambda a: np.where(a >= 1, 1 / np.maximum(a, 1), 0.0)
def mv(a, f): a = a.copy(); one = f & (a == 1); two = f & (a == 2); a[one] = 2; a[two] = 1; return a
h = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 2 for q in D.qk]); rng = np.random.default_rng(0); out = {}
def price(name, U, f):
    f = f & U; d = rr(mv(t, f)) - rr(t); idx = np.where(U)[0]; jj = []
    for _ in range(2000):
        j = np.zeros(len(t), bool); j[rng.choice(idx, f.sum(), replace=False)] = True; jj.append((rr(mv(t, j)) - rr(t)).sum())
    out[name] = dict(region=int(U.sum()), fires=int(f.sum()), gain=round(float(d.sum()), 2), resc=int((d > 0).sum()),
                     brk=int((d < 0).sum()), half0=round(float(d[h == 0].sum()), 2), half1=round(float(d[h == 1].sum()), 2),
                     jit_p95=round(float(np.quantile(jj, .95)), 2), jit_mean=round(float(np.mean(jj)), 2))
low = D.lib.values < 0.825; notwin = ~D.twin.values
for thr, gap in ((0.7, 0.2), (0.6, 0.2), (0.8, 0.2), (0.7, 0.1), (0.7, 0.3)):
    f = (D.s2.values >= thr) & (D.s2.values > D.s1.values + gap)
    price(f'S1 thr{thr} gap{gap} after r2b, twins out', low & notwin, f)
f = (D.s2.values >= 0.7) & (D.s2.values > D.s1.values + 0.2)
price('S1 0.7/0.2 weak (pos) lists only', low & notwin & D.pos.values, f)
price('S1 0.7/0.2 non-weak only', low & notwin & ~D.pos.values, f)
price('S1 0.7/0.2 incl lib>=0.825', notwin, f)
out['twins_dropped'] = int(D.twin.sum()); out['r2b_fires'] = int(D.r2b.sum()); out['overlap_S1_r2b'] = int((f & D.r2b.values).sum())
json.dump(out, open(W + 'an_sib3.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
