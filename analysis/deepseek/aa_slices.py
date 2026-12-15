import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897

sm = pd.read_parquet(W / "aa_selfmatch.parquet").set_index("key")
res = pd.read_csv(W / "aa_rescore.csv").set_index("key")
base = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"]).set_index("key")
ident = pd.read_parquet(W / "analog_identity.parquet")
best_t = ident.groupby("key").tan.max()

df = pd.DataFrame(index=sm.index)
df["self_modcos"] = sm.self_modcos
df["self_nmatch"] = sm.self_nmatch
df["base"] = base.rank_model.reindex(df.index).astype(float)
df["arm"] = res["rank_same_e4_sum"].reindex(df.index).astype(float)
df["best_t"] = best_t.reindex(df.index)
df["lib_known"] = df.self_modcos >= 0.6


def gain(idx):
    r = df.loc[idx, "arm"].astype(float)
    b = df.loc[idx, "base"].astype(float)
    return float(np.nanmean(np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0) -
                            np.where(b <= 5, 1 / (2 * np.maximum(b, 1)), 0)))


print("n", len(df))
print("library-known (self modcos>=0.6):", int(df.lib_known.sum()), "/", len(df))
print("self modcos >=0.999:", int((df.self_modcos >= 0.999).sum()))
print("\n5-slot mrr5 delta of deployed arm (same adduct, cos^4, sum) vs base:")
for label, idx in [
    ("all", df.index),
    ("library-known", df[df.lib_known].index),
    ("NOT library-known", df[~df.lib_known].index),
    ("best distinct analogue <0.30", df[df.best_t < 0.30].index),
    ("0.30-0.45", df[(df.best_t >= 0.30) & (df.best_t < 0.45)].index),
    ("0.45-0.60", df[(df.best_t >= 0.45) & (df.best_t < 0.60)].index),
    (">=0.60", df[df.best_t >= 0.60].index),
]:
    if len(idx):
        print(f"  {label:32s} n {len(idx):3d}  delta {gain(idx):+.5f}  "
              f"top5 {float((df.loc[idx, 'arm'] <= 5).mean()):.2f}")

print("\ngain if the hidden set matched each analogue-density bucket (weighted by bucket share):")
for lo, hi in [(0, .3), (.3, .45), (.45, .6), (.6, 1.01)]:
    idx = df[(df.best_t >= lo) & (df.best_t < hi)].index
    print(f"  T [{lo:.2f},{hi:.2f}) n {len(idx):3d} share {len(idx)/len(df):.2f} delta {gain(idx):+.5f}")

print("\nbench composition vs the four non-library queries:")
print(df[~df.lib_known][["self_modcos", "self_nmatch", "best_t", "arm", "base"]].to_string())
