"""AN_SIB4: SIB fire rate + precision on NON-example queries (main's question).
A) work/isobench/features.parquet: same-formula candidate lists for gnps/riken/... queries (not enveda-np-examples),
   ordered by z(glacier_ft2)+z(metfrag)+0.25 z(pop) (a stand-in pipeline order). Truth key removed from the references.
B) the 12 real visible commit lists (work/runlogs/p531nl/c2_real_dryrun.csv). Output work/an_sib4.json"""
import json, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog('rdApp.*')
G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ex = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
EXK = list(ex.inchikey14); EXF = [G.GetFingerprint(Chem.MolFromSmiles(s)) for s in ex.normalized_smiles]
def sib(smi, drop=None):
    m = Chem.MolFromSmiles(smi)
    if m is None: return 0.0
    v = DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(m), EXF)
    return max(x for k, x in zip(EXK, v) if k != drop)
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
d = pd.read_parquet('work/isobench/features.parquet')
d = d[~d.mid.str.contains('enveda', case=False)]
out = {'A_src': d.mid.str.split(':').str[0].drop_duplicates().tolist()}
n = fires = resc = brk = twin_truth = any_twin_top2 = 0
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2: continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    g = g.iloc[np.argsort(-s, kind='stable')]
    tk = mid.split(':')[1][:14]; n += 1
    s1, s2 = sib(g.smiles.iloc[0], tk), sib(g.smiles.iloc[1], tk)
    t = int(np.argmax(g.truth.values)) + 1
    twin_truth += sib(g.smiles.iloc[t - 1], tk) >= 0.7; any_twin_top2 += max(s1, s2) >= 0.7
    if s2 >= 0.7 and s2 > s1 + 0.2:
        fires += 1; resc += t == 2; brk += t == 1
out['A'] = dict(queries=n, fires=fires, fire_rate=round(fires / max(n, 1), 4), rescues=resc, breaks=brk,
                truth_twin_rate=round(twin_truth / max(n, 1), 4), top2_any_twin_rate=round(any_twin_top2 / max(n, 1), 4))
c = pd.read_csv('work/runlogs/p531nl/c2_real_dryrun.csv', dtype=str, keep_default_na=False)
B = []
for mid, x in zip(c.molecule_id, c.smiles):
    L = x.split(';')
    if len(L) < 2: continue
    s1, s2 = sib(L[0]), sib(L[1]); B.append((mid, round(s1, 2), round(s2, 2), bool(s2 >= 0.7 and s2 > s1 + 0.2)))
out['B_visible_lists'] = dict(n=len(B), fires=sum(b[3] for b in B), max_s2=max([b[2] for b in B] or [0]), rows=B)
json.dump(out, open('analysis/deepseek/work/an_sib4.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'B_visible_lists'}, indent=1)); print({k: v for k, v in out['B_visible_lists'].items() if k != 'rows'})
