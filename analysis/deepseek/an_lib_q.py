import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
for v in ["cold_train", "cold_train_ext", "cold_ext"]:
    A = pd.read_parquet(f"{W}/nb_{v}.parquet")
    print("==", v)
    print(A[A.key.isin(["QENIEKBNMDEDCS", "OZUIYPGAVFHXFQ"])].sort_values(["key", "prank"]).to_string())
