import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
ext = set(pd.read_parquet(f"{W}/ext_struct.parquet").ik.astype(str))
train = set(pd.read_parquet(f"{W}/train_full_struct.parquet").ik.astype(str))

ca = pd.read_parquet(f"{W}/nb_cold_train.parquet").set_index(["key", "prank"])
cb = pd.read_parquet(f"{W}/nb_cold_train_ext.parquet").set_index(["key", "prank"])
j = ca.join(cb, lsuffix="_a", rsuffix="_b", how="inner")
own = j[j.libkey_a != j.libkey_b].reset_index()
new_keys = own.libkey_b
print("changed slots", len(own))
print("of which new libkey in ext", int(new_keys.isin(ext).sum()), "| in train", int(new_keys.isin(train).sum()),
      "| in neither", int((~new_keys.isin(ext) & ~new_keys.isin(train)).sum()))
print("distinct ext keys that entered:", sorted(set(new_keys[new_keys.isin(ext)])))
print("distinct train keys displaced out:", len(set(own.libkey_a) - set(new_keys)))
print("per molecule:")
print(own.groupby("key").agg(changed=("prank", "size"),
                             ext_in=("libkey_b", lambda s: int(s.isin(ext).sum()))).to_string())

# ext structures in tier, from the coverage artefact
cov = pd.read_parquet(f"{W}/ext_tier_coverage.parquet")
print("\ncoverage: molecules with >=1 ext structure in tier", int((cov.n_ext > 0).sum()),
      "| ext-only", int((cov.n_ext_new > 0).sum()),
      "| ext-only rows", int(cov.n_ext_new.sum()), "of", int(cov.n_tier.sum()), "| median tier", float(cov.n_tier.median()))
