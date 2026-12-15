import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
for f in ("work/visible_test_matched.parquet","work/validation_intel/visible_test_truth.parquet"):
    try:
        t=pd.read_parquet(R/f)
        print("\n==",f,t.shape,list(t.columns))
        print(t.head(3).to_string()[:2000])
    except Exception as e:
        print(f,"ERR",e)
