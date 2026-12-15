import pandas as pd, numpy as np
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
for k in (0,1,2):
    t=pd.read_parquet(R/f"work/msgpt/sim{k}_test.parquet",columns=["molecule_id","ms2_mzs","ms2_normalized_intensities","adduct"])
    L=t.ms2_mzs.map(len)
    print(k, "rows",len(t),"len q",np.percentile(L,[0,25,50,75,90,99,100]).round(0).tolist())
t=pd.read_parquet(R/"data/test.parquet",columns=["ms2_mzs"])
L=t.ms2_mzs.map(len); print("real test", np.percentile(L,[0,25,50,75,90,99,100]).round(0).tolist())
