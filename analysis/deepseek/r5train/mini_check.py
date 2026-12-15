import pandas as pd, os
base = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\mini"
print("base", base, "cwd", os.getcwd())
for f in ["mini_train.parquet", "mini_pool.parquet", "mini_manifest.parquet"]:
    p = os.path.join(base, f)
    print(f, "exists", os.path.exists(p))
    if not os.path.exists(p):
        continue
    d = pd.read_parquet(p)
    print("   shape", d.shape)
    if "inchikey14" in d.columns:
        print("   mols", d.inchikey14.nunique(), "rows", len(d),
              "specs/mol", round(len(d) / d.inchikey14.nunique(), 2))
    else:
        print("   cols", list(d.columns))
