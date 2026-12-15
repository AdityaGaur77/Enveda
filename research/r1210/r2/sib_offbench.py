"""SIB on leak-free benches that are NOT np-examples: how often does it fire, and is it right?
Lists = pool ranked by e160 weights (V10 .48, V9 .22, CP .16, V11 .14 on z). SIB: rank2 sib>=0.7 and sib2>sib1+0.2."""
import pickle, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
G=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
tr=pq.read_table('data/train.parquet',columns=['ingest_lib','inchikey14','normalized_smiles']).to_pandas()
ex=tr[tr.ingest_lib=='enveda-np-examples'].drop_duplicates('inchikey14')
EXK=list(ex.inchikey14); EXF=[G.GetFingerprint(Chem.MolFromSmiles(s)) for s in ex.normalized_smiles]
libs=tr.groupby('inchikey14').ingest_lib.agg(lambda s: ','.join(sorted(set(s))))
def sib(smi,drop):
    m=Chem.MolFromSmiles(smi)
    if m is None: return 0.0
    s=DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(m),EXF); return max(x for x,k in zip(s,EXK) if k!=drop)
def z(v):
    v=np.asarray(v,float); ok=np.isfinite(v); v=np.where(ok,v,np.nanmean(v) if ok.any() else 0); s=v.std(); return (v-v.mean())/s if s>0 else v*0
W={'v10':.48,'v9':.22,'cp':.16,'v11':.14}
for f in ('r5_scores_300.pkl','r5_scores_1000.pkl','r8_tims_scores_300.pkl'):
    try: rows=pickle.load(open('analysis/deepseek/work/'+f,'rb'))['rows']
    except Exception as e: print(f,e); continue
    n=fires=resc=brk=isex=0; srcs={}
    for r in rows:
        qk=r['qk']; n+=1; isex+=qk in set(EXK)
        src=libs.get(qk,'?'); srcs[src]=srcs.get(src,0)+1
        if len(r['smiles'])<2: continue
        sc=sum(w*z(r[k]) for k,w in W.items()); o=np.argsort(-sc); top=[r['smiles'][o[0]],r['smiles'][o[1]]]; kk=[r['keys'][o[0]],r['keys'][o[1]]]
        s1,s2=sib(top[0],qk),sib(top[1],qk)
        if s2>=0.7 and s2>s1+0.2:
            fires+=1; resc+=kk[1]==qk; brk+=kk[0]==qk
    print(f'{f}: queries {n} (np-examples {isex}) SIB fires {fires} rescue {resc} break {brk}')
    print('   sources:',sorted(srcs.items(),key=lambda t:-t[1])[:6])
