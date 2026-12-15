"""Assign each SIM truth a class (library / COCONUT / PubChem-only / nowhere) and print the
final bucket x class table + the hidden-mix reweighting arithmetic."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/budget"
M = pd.read_parquet(OUT / "sim_buckets.parquet")
N = len(M)

pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                     columns=["key", "src", "train_sid"])
pm["key"] = pm.key.astype(str)
print("pool src counts:", pm.src.value_counts().to_dict())
pool_keys = set(pm.key)
lib_keys = set(pm.key[pm.src == 1])
np_keys = set(pm.key[pm.src == 3])

ck = pd.read_parquet(R / "ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet",
                     columns=["official_key14"])
coco_keys = set(ck.official_key14.astype(str))
print("coconut keys", len(coco_keys), "of which in pool", len(coco_keys & pool_keys))

ik = M.ik.astype(str)
M["klass"] = np.select(
    [M.cls1.astype(bool), ik.isin(coco_keys), ik.isin(pool_keys)],
    ["class1_libhit", "class2_coconut", "class2_pubchem_only"], default="class3_absent")
print("\nclass counts (SIM):\n", M.klass.value_counts().to_string())
print("klass x cls1:\n", pd.crosstab(M.cls1, M.klass).to_string())

g = M.groupby("klass").agg(n=("mid", "size"), top1=("rank", lambda r: (r == 1).mean()),
                           mrr=("rr", "mean"), in25=("rank", lambda r: (r > 0).mean()),
                           b=("bucket", lambda b: (b == "b_2_5").mean()))
g["share"] = g.n / N
g["mrr_mass"] = g.mrr * g.share
print("\nby class:")
print(g.round(3).to_string())

print("\nclass x bucket counts:")
print(pd.crosstab(M.klass, M.bucket).to_string())

# ---------------------------------------------------------------------------------------------
# hidden mix: probes give MRR masses; SIM gives the conditional shape of ranks 2-5 and 6-25
b = M[M.bucket == "b_2_5"]
c = M[M.bucket == "c_6_25"]
avg_b = float(np.mean(1.0 / b["rank"]))
avg_c = float(np.mean(1.0 / c["rank"]))
HID = dict(rank1=0.440, mass_b=0.037, mass_c=0.004, absent=0.388)
share_b = HID["mass_b"] / avg_b
share_c = HID["mass_c"] / avg_c
print("\n--- hidden mix reconstruction (400-mol probe) ---")
print(f"SIM avg 1/rank: b {avg_b:.3f}  c {avg_c:.3f}")
print(f"implies molecule shares: rank1 {HID['rank1']:.3f}  b {share_b:.3f}  c {share_c:.3f}  "
      f"absent {HID['absent']:.3f}  (sum {HID['rank1']+share_b+share_c+HID['absent']:.3f})")
print(f"recall@25 = {HID['rank1']+share_b+share_c:.3f}")
rows = []
for name, s, mass in (("rank1", HID["rank1"], 0.440), ("b_2_5", share_b, HID["mass_b"]),
                      ("c_6_25", share_c, HID["mass_c"]), ("absent", HID["absent"], 0.0)):
    to1 = s - mass          # all to rank 1
    to3 = s * (1 / 3) - mass  # all to rank 3
    to5 = s * (1 / 5) - mass
    rows.append(dict(bucket=name, share=s, mrr_mass=mass, gain_all_to_rank1=to1,
                     gain_all_to_rank3=to3, gain_all_to_rank5=to5,
                     gain_10pct_recovered_at_rank3=0.10 * to3))
print(pd.DataFrame(rows).round(4).to_string(index=False))

print("\n--- per-method arithmetic on the absent bucket ---")
for prec, rk in ((0.05, 1), (0.05, 3), (0.10, 3), (0.15, 3), (0.10, 5), (0.20, 5)):
    print(f"  find {prec:.0%} of absent at rank <= {rk}: +{HID['absent']*prec/rk:.4f} MRR")

M.to_parquet(OUT / "sim_buckets_class.parquet", index=False)
