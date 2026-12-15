import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda"); W=R/"analysis/deepseek/work"
x=pd.read_csv(W/"iso75_chemcheck.csv")
d=pd.read_parquet(W/"iso75_pairs.parquet")
bad=x[(x.key14_rdkit_t!=x.key14_row_t)|(x.key14_rdkit_i!=x.key14_row_i)]
print(bad[["mid","key14_row_t","key14_rdkit_t","key14_row_i","key14_rdkit_i"]].to_string())
for _,r in bad.iterrows():
    p=d[d.mid==r.mid].iloc[0]
    print("\n",r.mid)
    print("  T",p.t_smiles)
    print("  I",p.i_smiles)
