import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
for k in range(3):
    p = R / f"work/msgpt/sim{k}_test.parquet"
    d = pd.read_parquet(p)
    print(k, d.shape, d.columns.tolist())
    print(d.head(2).T.to_string()[:800])
    print("adducts", d.adduct.value_counts().head().to_dict() if "adduct" in d else None)
    print("---")
