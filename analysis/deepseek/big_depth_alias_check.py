from pathlib import Path
import sys

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "ext/sanpier__casmi-spectrum-model-v1"))
from features import structure

c3 = pd.read_parquet(ROOT / "analysis/deepseek/work/big_presence_class3_pool.parquet")
print("class3 columns", c3.columns.tolist())
sp = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet")
train_keys = set(sp.loc[sp.split == "train", "key"].astype(str))
val_keys = set(sp.loc[sp.split == "validation", "key"].astype(str))
rows = []
for row in c3.itertuples(index=False):
    smi = str(row.smi)
    try:
        key = structure(smi, 2048)[0]
    except Exception:
        key = None
    rows.append((row.key, key))
alias = pd.DataFrame(rows, columns=["raw_key", "sanpier_key"])
alias["in_train"] = alias.sanpier_key.isin(train_keys)
alias["in_validation"] = alias.sanpier_key.isin(val_keys)
tim = c3[c3.inst.astype(str).str.contains("tims", case=False) & c3.pc].copy()
tim["sanpier_key"] = alias.sanpier_key
print("tims in PubChem tier", len(tim))
print("tims in sanpier train", int(tim.sanpier_key.isin(train_keys).sum()))
print("tims in sanpier validation", int(tim.sanpier_key.isin(val_keys).sum()))
print("tims absent from sanpier list", int((~tim.sanpier_key.isin(train_keys | val_keys)).sum()))
print("all class3 in train", int(alias.in_train.sum()), "in validation", int(alias.in_validation.sum()))
print("examples", tim[["key", "sanpier_key"]].head(10).to_string(index=False))
tim.to_csv(ROOT / "analysis/deepseek/big_depth_alias_keys.csv", index=False)
print("alias check complete")
