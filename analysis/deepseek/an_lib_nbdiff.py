"""Do the external libraries change the deployed neighbour lists at all? Exact row-level comparison."""
import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"


def cmp(a, b):
    A = pd.read_parquet(f"{W}/nb_{a}.parquet")
    B = pd.read_parquet(f"{W}/nb_{b}.parquet")
    key = ["key", "prank"]
    A2 = A.sort_values(key).reset_index(drop=True)
    B2 = B.sort_values(key).reset_index(drop=True)
    same_rows = len(A2) == len(B2)
    print(f"\n{a} vs {b}: rows {len(A)} / {len(B)}, molecules {A.key.nunique()} / {B.key.nunique()}")
    if not same_rows:
        mk = set(A.key) | set(B.key)
        print("  molecules only in", a, len(set(A.key) - set(B.key)), "| only in", b, len(set(B.key) - set(A.key)))
        both = A2.merge(B2, on=key, suffixes=("_a", "_b"))
        print(f"  shared (molecule,prank) slots {len(both)}")
        print("  same libkey", float((both.libkey_a == both.libkey_b).mean()),
              "| max |dcos|", float((both.modcos_a - both.modcos_b).abs().max()),
              "| mean |dcos|", float((both.modcos_a - both.modcos_b).abs().mean()))
        return
    same = (A2.libkey == B2.libkey)
    print("  identical libkey per slot", float(same.mean()), "| identical modcos", float((A2.modcos == B2.modcos).mean()))
    print("  max |dcos|", float((A2.modcos - B2.modcos).abs().max()))


for a, b in [("warm_train", "warm_train_ext"), ("cold_train", "cold_train_ext")]:
    cmp(a, b)
