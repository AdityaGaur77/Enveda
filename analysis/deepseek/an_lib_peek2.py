import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
for v in ["warm_train", "warm_train_ext", "cold_train", "cold_train_ext", "cold_ext"]:
    A = pd.read_parquet(f"{W}/nb_{v}.parquet")
    print(v, A.shape, list(A.columns))
    print(A.head(2).to_string())
    print()
