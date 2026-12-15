import json

import numpy as np

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"


def rows(v):
    d = json.load(open(f"{W}/score_{v}.json"))
    return {r["key"]: r for r in d["rows"]}, d


def contrib(r):
    return 0.0 if r is None else (1.0 / (2 * r) if r <= 5 else 0.0)


A, da = rows("cold_train")
B, db = rows("cold_train_ext")
keys = [k for k in A if k in B]
a = np.array([contrib(A[k].get("rank_amax")) for k in keys])
b = np.array([contrib(B[k].get("rank_amax")) for k in keys])
d = b - a
print("molecules", len(keys), "cold mrr5", a.mean(), "cold+ext", b.mean(), "delta", d.mean(),
      "gain delta", 0.4 * (796 / 897) * d.mean())
print("rescued (better rank)", int((d > 0).sum()), "broken", int((d < 0).sum()))

rng = np.random.default_rng(0)
bs = []
n = len(d)
for _ in range(4000):
    i = rng.integers(0, n, n)
    bs.append(d[i].mean())
bs = np.array(bs)
print(f"paired bootstrap delta mrr5 {d.mean():+.5f} 95% [{np.percentile(bs, 2.5):+.5f},{np.percentile(bs, 97.5):+.5f}]"
      f"  gain 95% [{0.4*(796/897)*np.percentile(bs,2.5):+.5f},{0.4*(796/897)*np.percentile(bs,97.5):+.5f}]")
print("p(delta<=0)", float((bs <= 0).mean()))

# per-molecule rank movement detail
moved = [(k, A[k].get("rank_amax"), B[k].get("rank_amax")) for k in keys if A[k].get("rank_amax") != B[k].get("rank_amax")]
print("molecules with changed analogue rank", len(moved))
for m in moved[:15]:
    print("  ", m)

# how many slots does ext own in the cold+ext list?
import pandas as pd

ca = pd.read_parquet(f"{W}/nb_cold_train.parquet").set_index(["key", "prank"])
cb = pd.read_parquet(f"{W}/nb_cold_train_ext.parquet").set_index(["key", "prank"])
j = ca.join(cb, lsuffix="_a", rsuffix="_b", how="inner")
own = j[j.libkey_a != j.libkey_b]
print("slots changed by ext", len(own), "of", len(j), "| molecules", own.reset_index().key.nunique())
print("ext-owned slots", len(own))
