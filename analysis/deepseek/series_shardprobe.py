import pandas as pd

R = r"C:\Users\adity\Downloads\Enveda"
import pathlib
R = pathlib.Path(R)
t = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_truth.parquet")
print("truth", t.shape, "mids", t.mid.nunique())
print(t.shard.value_counts().sort_index().to_dict())
print(t.groupby("shard").mid.nunique().to_dict())
print(t.groupby("shard").src.value_counts().to_dict())
sets = {}
for k in range(3):
    d = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet")
    sets[k] = set(d.molecule_id.astype(str))
    print("test", k, len(sets[k]))
for s in range(6):
    m = set(t[t.shard == s].mid.astype(str))
    hit = {k: len(m & v) for k, v in sets.items()}
    print("shard", s, "mids", len(m), "overlap", hit)
