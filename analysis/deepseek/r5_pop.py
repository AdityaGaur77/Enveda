"""Population description for the report: clean held-out set, pool sizes, truth-in-pool."""
import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.concat([pd.read_parquet(WORK + "/r5_queries2.parquet"),
               pd.read_parquet(WORK + "/r5_queries2_extra.parquet")], ignore_index=True)
q = q.drop_duplicates("key", keep="last")
tr = pd.read_parquet(WORK + "/r5_train_scorekeys.parquet")
train_raw = set(tr.inchikey14.astype(str))
train_can = set(tr.skey.astype(str)) - {""}
q["leak"] = q.key.astype(str).isin(train_raw) | q.truth_skey.astype(str).isin(train_can)
scored150 = set(open(WORK + "/r5_keys150.txt").read().split())
extra = set(open(WORK + "/r5_keys_extra.txt").read().split())
q = q[q.key.astype(str).isin(scored150 | extra)].copy()
q["grp"] = ["main" if str(k) in scored150 else "extra" for k in q.key]
print("scored now: main %d (leak %d) + extra %d = %d clean %d" % (
    (q.grp == "main").sum(), int(((q.grp == "main") & q.leak).sum()), (q.grp == "extra").sum(),
    len(q), int((~q.leak).sum())))
c = q[~q.leak]
for g in ("main", "extra", "all"):
    s = c if g == "all" else c[c.grp == g]
    print("%-5s n=%3d  pool median %6.0f  p90 %6.0f  truth_in(pool) %3d (%.2f)"
          "  pool>=300 %3d  pool>=1000 %3d" % (
              g, len(s), s.pool.median(), s.pool.quantile(.9), int(s.truth_in.sum()),
              s.truth_in.mean(), int((s.pool >= 300).sum()), int((s.pool >= 1000).sum())))
print("instruments:", c.instrument.value_counts().to_dict())
print("adducts:", c.adduct.value_counts().to_dict())
