import pandas as pd

df = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_frag_anchors_warm.parquet")
print(list(df.columns))
print(df.head(2).to_string()[:500])
print(df.iloc[0]["mzs"][:5] if "mzs" in df.columns else "")
