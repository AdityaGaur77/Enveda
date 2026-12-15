import pandas as pd, numpy as np, glob, os
R = r"C:/Users/adity/Downloads/Enveda"
for p in sorted(glob.glob(R + "/work/msgpt/sim*_test.parquet"))[:3]:
    d = pd.read_parquet(p)
    print(os.path.basename(p), d.shape, list(d.columns))
    print(d.head(3).to_string()[:1500])
    print()
