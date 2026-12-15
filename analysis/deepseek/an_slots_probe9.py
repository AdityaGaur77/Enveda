import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\work\msgpt")
for n in ["sim0_test.parquet", "sim1_test.parquet", "sim2_test.parquet"]:
    df = pd.read_parquet(W / n)
    print(n, df.shape, df.columns.tolist())
    print(df.head(2).to_string()[:1200])
    print("ids", df.molecule_id.nunique() if "molecule_id" in df else None,
          "adducts", df.adduct.value_counts().head(6).to_dict())
    print()
