"""AN_POPISO probe 1: rank_rows schema + popularity join feasibility."""
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
rk = pd.concat([pd.read_parquet(R + "/work/out_v69-fair%d/rank_rows.parquet" % k).assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
print("rows", len(rk), "mids", rk.mid.nunique())
print("cols:", list(rk.columns))
g = rk[rk.mid == rk.mid.iloc[0]]
print(g[["mid", "sub_rank", "is_truth", "formula", "key", "fused_score", "v_rank", "pc_rank"]].head(12).to_string())
print("sub_rank dtype", rk.sub_rank.dtype, "dup sub_rank within mid:",
      int((rk.groupby("mid").sub_rank.apply(lambda s: s.duplicated().sum())).sum()))
print("is_truth per mid:", rk.groupby("mid").is_truth.sum().value_counts().to_dict())

pop = pd.read_csv(R + "/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",
                  usecols=["inchikey14", "pop"])
pop = pop.drop_duplicates("inchikey14")
print("pop rows", len(pop), "pop null", pop["pop"].isna().sum())
keys = set(rk.key.astype(str))
pk = set(pop.inchikey14.astype(str))
print("rank_rows keys covered by pop:", len(keys & pk), "/", len(keys))
