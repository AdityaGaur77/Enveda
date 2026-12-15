import pandas as pd, glob, json
R = r"C:\Users\adity\Downloads\Enveda"
for d in sorted(glob.glob(R + r"\work\out_v66-sim*")):
    print("==", d)
    for f in ("rank_rows.parquet", "sim_truth.csv", "sim_ranks.csv"):
        p = d + "\\" + f
        try:
            if f.endswith(".parquet"):
                df = pd.read_parquet(p)
                print(f, df.shape, list(df.columns)[:25])
                print(df.head(3).to_string()[:800])
            else:
                df = pd.read_csv(p)
                print(f, df.shape, list(df.columns))
                print(df.head(3).to_string()[:500])
        except Exception as e:
            print(f, "ERR", e)
    break
