import pandas as pd, json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis/deepseek/work")
for f in ("big_depth_population.parquet", "big_depth_windows.parquet", "big_depth_tims_spectra.parquet"):
    df = pd.read_parquet(W / f)
    print("==", f, df.shape)
    print(df.dtypes.to_string())
    print(df.head(3).to_string()[:2000])
    print()
