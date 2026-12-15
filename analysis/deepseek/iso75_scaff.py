import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
R=Path(r"C:/Users/adity/Downloads/Enveda"); W=R/"analysis/deepseek/work"
d=pd.read_parquet(W/"iso75_pairs.parquet")
rows=[]
for _,r in d.iterrows():
    mt=Chem.MolFromSmiles(r['t_smiles']); mi=Chem.MolFromSmiles(r['i_smiles'])
    st=MurckoScaffold.GetScaffoldForMol(mt); si=MurckoScaffold.GetScaffoldForMol(mi)
    gt=MurckoScaffold.MakeScaffoldGeneric(st); gi=MurckoScaffold.MakeScaffoldGeneric(si)
    smt=Chem.MolToSmiles(st); smi=Chem.MolToSmiles(si)
    rows.append(dict(mid=r['mid'], ship=r['ship'],
                     scaff_equal=int(smt==smi), gen_equal=int(Chem.MolToSmiles(gt)==Chem.MolToSmiles(gi)),
                     scaff_t=smt, scaff_i=smi))
x=pd.DataFrame(rows)
print(x[["mid","ship","scaff_equal","gen_equal"]].to_string())
print("\nscaffold equal", int(x.scaff_equal.sum()), "generic equal", int(x.gen_equal.sum()))
x.to_csv(W/"iso75_scaff.csv",index=False)
