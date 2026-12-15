"""AN_SIB: "Enveda sibling prior". Does a candidate's max Tanimoto to Enveda's OWN example molecules (enveda-np-examples,
leave-one-out: the query itself is removed) pick the truth among same-formula isomers?
Bench: web1208_np (209 np-example queries, all COCONUT same-formula structures + truth) with leak-free CV scores
(V10/V9/CP/V11). Also the v69 real pipeline lists (rank-2 promotion rule).
Controls: sibling score permuted within each list (500 draws); reference set = 249 random COCONUT NPs instead of examples.
Output analysis/deepseek/work/an_sib.json"""
import json, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/work/'
G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def fp(s):
    m = Chem.MolFromSmiles(s); return G.GetFingerprint(m) if m is not None else None

ex = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
EX = {k: fp(s) for k, s in zip(ex.inchikey14, ex.normalized_smiles)}; EX = {k: v for k, v in EX.items() if v is not None}
pool = pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'src'])
rnd = pool[pool.src >= 2].sample(len(EX), random_state=1)
RN = {k: fp(s) for k, s in zip(rnd.key, rnd.smiles)}; RN = {k: v for k, v in RN.items() if v is not None}

def sib(smi, ref, drop):
    f = fp(smi)
    if f is None: return 0.0
    keys = [k for k in ref if k != drop]; fps = [ref[k] for k in keys]
    return max(DataStructs.BulkTanimotoSimilarity(f, fps)) if fps else 0.0

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v); v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

out = {}
# ---- 1. np pools: truth vs same-formula decoys
rows = pd.read_pickle(W + 'web1208_np_scores.pkl')['rows']
rng = np.random.default_rng(0); R = []
for r in rows:
    q = r['qk']; ks = r['keys']
    if q not in ks or len(ks) < 3: continue
    t = ks.index(q)
    se = np.array([sib(s, EX, q) for s in r['smiles']]); sr = np.array([sib(s, RN, q) for s in r['smiles']])
    neu = 0.48 * z(r['v10']) + 0.22 * z(r['v9']) + 0.16 * z(r['cp']) + 0.14 * z(r['v11'])
    R.append(dict(q=q, t=t, se=se, sr=sr, neu=neu, n=len(ks)))
def mrr(score, d): o = np.argsort(-score, kind='stable'); return 1.0 / (list(o).index(d['t']) + 1)
def top1(score, d): return float(np.argmax(score) == d['t'])
res = {}
res['n_queries'] = len(R); res['median_pool'] = float(np.median([d['n'] for d in R]))
res['truth_sib_ge07'] = round(np.mean([d['se'][d['t']] >= 0.7 for d in R]), 3)
res['decoy_sib_ge07'] = round(np.mean([np.mean(np.delete(d['se'], d['t']) >= 0.7) for d in R]), 4)
res['truth_rand_ge07'] = round(np.mean([d['sr'][d['t']] >= 0.7 for d in R]), 3)
res['decoy_rand_ge07'] = round(np.mean([np.mean(np.delete(d['sr'], d['t']) >= 0.7) for d in R]), 4)
res['auc_sib'] = round(np.mean([np.mean(d['se'][d['t']] > np.delete(d['se'], d['t'])) + 0.5 * np.mean(d['se'][d['t']] == np.delete(d['se'], d['t'])) for d in R]), 3)
res['auc_rand'] = round(np.mean([np.mean(d['sr'][d['t']] > np.delete(d['sr'], d['t'])) + 0.5 * np.mean(d['sr'][d['t']] == np.delete(d['sr'], d['t'])) for d in R]), 3)
for lam in (0.0, 0.5, 1.0, 2.0):
    res[f'mrr_neu+{lam}sib'] = round(np.mean([mrr(d['neu'] + lam * z(d['se']), d) for d in R]), 4)
    res[f'top1_neu+{lam}sib'] = round(np.mean([top1(d['neu'] + lam * z(d['se']), d) for d in R]), 4)
    res[f'mrr_neu+{lam}rand'] = round(np.mean([mrr(d['neu'] + lam * z(d['sr']), d) for d in R]), 4)
    perm = []
    for _ in range(200):
        perm.append(np.mean([mrr(d['neu'] + lam * z(rng.permutation(d['se'])), d) for d in R]))
    res[f'mrr_neu+{lam}perm_p95'] = round(float(np.quantile(perm, .95)), 4)
out['np_pools'] = res
json.dump(out, open(W + 'an_sib.json', 'w'), indent=1); print(json.dumps(out, indent=1))
