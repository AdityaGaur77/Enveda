"""AN-SELF2 quick look at the arm matrix before the formal evaluator."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
OUT = W / "an_self2"


def mrr(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)))


def mrr5(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 5), 1.0 / np.maximum(r, 1), 0.0)))


def main():
    df = pd.read_parquet(OUT / "ranks.parquet")
    cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
    info = pd.read_parquet(OUT / "score_info.parquet").set_index("key")
    df = df.loc[info.index]
    fit = np.array([int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0 for k in df.index])
    ship = df["train|max|allow|t0.00|none0.00"].values
    print("n", len(df), "fit", fit.sum(), "test", (~fit).sum())
    print("ship mrr25", mrr(ship), "mrr5", mrr5(ship), "top1", np.mean(ship == 1))
    for cid in ["train|sum|allow|t0.00|none0.00"]:
        v = df[cid].values
        print(cid, "mrr25", round(mrr(v), 5), "mrr5", round(mrr5(v), 5),
              "diff rows", int((v != ship).sum()), "wins", int((v < ship).sum()),
              "losses", int((v > ship).sum()))
    # all non-train configs: how many change any rank
    rows = []
    for cid in cfg.index:
        if cfg.loc[cid, "src"] in ("train",):
            continue
        v = df[cid].values
        rows.append((cid, mrr(v), mrr5(v), int((v != ship).sum()), int((v < ship).sum()),
                     int((v > ship).sum())))
    t = pd.DataFrame(rows, columns=["id", "mrr25", "mrr5", "changed", "wins", "losses"])
    print("\nnontrivial configs:", int((t.changed > 0).sum()), "/", len(t))
    print(t.sort_values("changed", ascending=False).head(25).to_string())
    print("\nbest by mrr25:")
    print(t.sort_values("mrr25", ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
