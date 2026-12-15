"""Rebuild the per-query candidate pools with tautomer-canonical (competition score_key) identity.

Input : work/r5_pool_cands.parquet  (qk, ck raw, smiles, src, pop)
        work/r5_scorekeys.parquet   (smiles, skey)
        work/r5_queries.parquet
Output: work/r5_pool_cands2.parquet (qk, skey, smiles, src, pop, raw)
        work/r5_queries2.parquet     (key, truth_skey, formula, exact_mass, adduct, instrument, n_spec)
        work/r5_pool_stats2.json
"""
import json
import numpy as np
import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"

cand = pd.read_parquet(WORK + "/r5_pool_cands.parquet")
km = pd.read_parquet(WORK + "/r5_scorekeys.parquet")
q = pd.read_parquet(WORK + "/r5_queries.parquet")

smap = {s: (k if k else "") for s, k in zip(km.smiles.astype(str), km.skey.astype(str))}
cand["skey"] = [smap.get(s, "") or r for s, r in zip(cand.smiles.astype(str), cand.ck.astype(str))]
q["truth_skey"] = [smap.get(s, "") or k for s, k in zip(q.smiles.astype(str), q.key.astype(str))]
print("cand rows", len(cand), "empty skey", int((cand.skey == "").sum()))

prio = {"pubchem": 0, "pool": 1, "coconut": 2}
cand["pr"] = cand.src.map(prio).fillna(3).astype(int)
cand = cand.sort_values(["qk", "skey", "pr", "pop"], ascending=[True, True, True, False])
ded = cand.drop_duplicates(["qk", "skey"], keep="first").copy()
print("after canonical dedup", len(ded), "queries", ded.qk.nunique())

# drop rows with unusable keys
ded = ded[ded.skey.astype(str).str.len() == 14]
sizes = ded.groupby("qk").size()
print("pool sizes: median %.0f p10 %.0f p90 %.0f min %d max %d" % (
    sizes.median(), sizes.quantile(.1), sizes.quantile(.9), sizes.min(), sizes.max()))

pres = set(ded.qk) & set(q.key)
tpres = 0
rows = []
for r in q.itertuples(index=False):
    sub = ded[ded.qk == str(r.key)]
    ok = bool((sub.skey == str(r.truth_skey)).any())
    tpres += ok
    rows.append(dict(key=r.key, truth_skey=r.truth_skey, formula=r.formula,
                     exact_mass=float(r.exact_mass), adduct=r.adduct,
                     instrument=r.instrument, n_spec=int(r.n_spec), pool=int(len(sub)),
                     truth_in=ok))
q2 = pd.DataFrame(rows)
q2.to_parquet(WORK + "/r5_queries2.parquet")
ded[["qk", "skey", "smiles", "src", "pop", "ck"]].rename(columns={"ck": "raw"}).to_parquet(
    WORK + "/r5_pool_cands2.parquet")
print("queries", len(q2), "truth in pool (canonical)", int(q2.truth_in.sum()), "= %.3f" % q2.truth_in.mean())
print("truth in pool (raw key)", int(sum(1 for r in q.itertuples(index=False)
      if (ded[ded.qk == str(r.key)].ck == str(r.key)).any())))
print("median pool of queries with a pool", q2[q2.pool > 0].pool.median())
json.dump(dict(n_q=len(q2), n_pool=int((q2.pool > 0).sum()), truth_in=int(q2.truth_in.sum()),
               sizes=q2.pool.describe().to_dict()), open(WORK + "/r5_pool_stats2.json", "w"), indent=1)
