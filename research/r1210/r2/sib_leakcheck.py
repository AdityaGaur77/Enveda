"""SIB leak check: for each bench query, the nearest OTHER np-example (Tanimoto, formula, same skeleton?).
Fires of the frozen rule: is the rank-2 truth's twin a near-copy (same formula, Tanimoto>=0.9) of the query?"""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as rmd
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
G=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
ex=pq.read_table('data/train.parquet',columns=['ingest_lib','inchikey14','normalized_smiles'],filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
M={k:Chem.MolFromSmiles(s) for k,s in zip(ex.inchikey14,ex.normalized_smiles)}
K=list(M); FP=[G.GetFingerprint(M[k]) for k in K]; FO=[rmd.CalcMolFormula(M[k]) for k in K]
SC=[Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(M[k])) for k in K]
q=pd.read_parquet('analysis/deepseek/work/web1208_v69_q.parquet')
rows=[]
for k,smi in zip(q.key,q.smiles):
    m=Chem.MolFromSmiles(smi); s=np.array(DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(m),FP))
    s[[i for i,x in enumerate(K) if x==k]]=-1; j=int(s.argmax())
    rows.append(dict(key=k,nn_tan=s[j],nn_same_formula=FO[j]==rmd.CalcMolFormula(m),
                     nn_same_scaffold=SC[j]==Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)),n_ge07=int((s>=0.7).sum())))
D=pd.DataFrame(rows)
print('queries',len(D),' with an example sibling >=0.7:',(D.nn_tan>=0.7).sum())
s=D[D.nn_tan>=0.7]
print('of those: same formula as query',s.nn_same_formula.sum(),' same Murcko scaffold',s.nn_same_scaffold.sum(),' Tanimoto>=0.9',(s.nn_tan>=0.9).sum())
print(s.sort_values('nn_tan',ascending=False).head(40).to_string(index=False))
D.to_csv('research/r1210/r2/sib_leakcheck.csv',index=False)
