import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
d=pd.read_parquet(R/"analysis/deepseek/work/iso75_pairs.parquet")
mids=set(d.mid)
for k in (0,1,2):
    t=pd.read_parquet(R/f"work/msgpt/sim{k}_test.parquet",columns=["molecule_id","adduct","precursor_mz","ionization_mode"])
    t["molecule_id"]=t.molecule_id.astype(str)
    ids=set(t.molecule_id)
    print(k, len(t), "mols", len(ids), "of75", len(ids&mids))
u=pd.concat([pd.read_parquet(R/f"work/msgpt/sim{k}_test.parquet",columns=["molecule_id"]).assign(k=k) for k in (0,1,2)])
u["molecule_id"]=u.molecule_id.astype(str)
print("union mols", u.molecule_id.nunique(), "of75", len(set(u.molecule_id)&mids))
print("missing", sorted(mids-set(u.molecule_id))[:10], len(mids-set(u.molecule_id)))
