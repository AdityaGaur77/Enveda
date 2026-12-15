import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
sm = pd.read_parquet(R / "work/cache/spec_meta.parquet")
print("spec_meta", sm.shape)
print(list(sm.columns))
print(sm.head(3).to_string())
for c in sm.columns:
    if sm[c].dtype == object:
        print(c, sm[c].astype(str).value_counts().head(6).to_dict())
