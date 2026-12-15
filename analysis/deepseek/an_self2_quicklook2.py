import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
OUT = W / "an_self2"


def mrr(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)))


df = pd.read_parquet(OUT / "ranks.parquet")
cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
info = pd.read_parquet(OUT / "score_info.parquet").set_index("key")
df = df.loc[info.index]
fit = np.array([int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0 for k in df.index])
ship = df["train|max|allow|t0.00|none0.00"].values
rows = []
for cid in cfg.index:
    v = df[cid].values
    rows.append(dict(id=cid, src=cfg.loc[cid, "src"], agg=cfg.loc[cid, "agg"],
                     label=cfg.loc[cid, "label"], tau=cfg.loc[cid, "tau"],
                     gate=cfg.loc[cid, "gate"], thr=cfg.loc[cid, "gate_thr"],
                     mrr=mrr(v), mrr_fit=mrr(v[fit]), mrr_test=mrr(v[~fit]),
                     changed=int((v != ship).sum()), wins=int((v < ship).sum()),
                     losses=int((v > ship).sum())))
t = pd.DataFrame(rows)
print(t.groupby("src").agg(best=("mrr", "max"), worst=("mrr", "min"), n=("mrr", "size"),
                           max_changed=("changed", "max")).to_string())
for src in ("train", "train+pseudo", "train+oracle"):
    s = t[t.src == src].sort_values("mrr", ascending=False)
    print("\n", src)
    print(s.head(12).to_string(index=False))
print("\nchanged rows by pseudo arm:")
s = t[(t.src == "train+pseudo")]
print(s.changed.value_counts().sort_index().to_dict())
print("\nsum vs max train only:")
print(t[t.src == "train"].to_string(index=False))
