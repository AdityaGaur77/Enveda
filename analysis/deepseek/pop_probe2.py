"""AN_POPISO probe 2: pop column vs CSV, ties within the shipped 25."""
import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
rk = pd.concat([pd.read_parquet(R + "/work/out_v69-fair%d/rank_rows.parquet" % k).assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
rk["key"] = rk.key.astype(str)

pop = pd.read_csv(R + "/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",
                  usecols=["inchikey14", "pop"]).drop_duplicates("inchikey14")
pmap = dict(zip(pop.inchikey14.astype(str), pop["pop"].astype(float)))
rk["pop_csv"] = rk.key.map(pmap)

b = rk[rk.sub_rank <= 25]
both = b.dropna(subset=["pop", "pop_csv"])
print("rows in shipped 25:", len(b), "| rows with both pop and pop_csv:", len(both))
if len(both):
    d = (both["pop"].astype(float) - both["pop_csv"]).abs()
    print("max |pop - pop_csv| =", d.max(), "| n mismatch >1e-9:", int((d > 1e-9).sum()))
print("pop null in top-25 rows:", int(b["pop"].isna().sum()), "/", len(b))
print("pop null overall:", int(rk["pop"].isna().sum()), "/", len(rk))

# ties inside the shipped 25
ties = b.groupby("mid").sub_rank.apply(lambda s: int(s.duplicated().sum()))
print("mids with tied sub_ranks inside 1..25:", int((ties > 0).sum()), "of", ties.size,
      "| total duplicated rank rows:", int(ties.sum()))
ex = ties[ties > 0]
print("example tied mids:", ex.head(5).to_dict())

# key duplicates within a mid top-25
kd = b.groupby(["mid", "key"]).size()
print("same key twice in one mid top-25:", int((kd > 1).sum()))
