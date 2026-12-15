"""Final numbers for an_gold.md: primary rule by md5 halves, engine-1 agreement counts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)

rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
rows = []
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank").reset_index(drop=True)
    if len(sub) < 2:
        continue
    rows.append(dict(mid=mid, ship=int(sub.is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0,
                     r1_v=int(sub.iloc[0].v_rank), r2_v=int(sub.iloc[1].v_rank),
                     half="fit" if int(hashlib.md5(mid.encode()).hexdigest(), 16) % 2 == 0 else "test"))
d = pd.DataFrame(rows)
d["fire"] = d.r2_v == 1


def boot(ind):
    v = np.asarray(ind, float)
    idx = rng.integers(0, len(v), size=(10000, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ev(sub):
    s = sub.ship.values
    fire = sub.fire.values
    gain = np.where(fire & (s == 2), 0.5, 0.) + np.where(fire & (s == 1), -0.5, 0.)
    lo, hi = boot(gain)
    return dict(n=len(sub), fires=int(fire.sum()), W=int((fire & (s == 2)).sum()),
                L=int((fire & (s == 1)).sum()), d=float(gain.mean()), ci=[lo, hi])


out = dict(all=ev(d), fit=ev(d[d.half == "fit"]), test=ev(d[d.half == "test"]))
for k, v in out.items():
    print(k, json.dumps(v))
print("\nshipped rank-1 is engine-1's rank-1:", int((d.r1_v == 1).sum()), "of", len(d),
      "| shipped rank-2 is engine-1's rank-1:", int((d.r2_v == 1).sum()))
print("C molecules (ship>=2):", int((d.ship >= 2).sum()))
print("C where shipped rank1 is engine-1 rank1:", int(((d.ship >= 2) & (d.r1_v == 1)).sum()))
W.write_text(W / "x", encoding="utf-8") if False else None
(W / "ag_final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved", W / "ag_final.json")
