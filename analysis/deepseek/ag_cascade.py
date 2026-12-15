"""Cascade of the three bucket-C rules on the judge (they all swap shipped ranks 1 and 2):

  R1 safe      : rank-2 row is engine-1's rank 1          (r2.v_rank == 1)
  R2 view      : rank-2 row wins a strict majority of the engine's model-view ranks
  R3 polarity  : rank-2 row wins both available polarity views

Each rule only fires where the earlier ones did not. Reports per-rule and cumulative
MRR@25 with a paired molecule bootstrap (10k, rng(0)), plus the residual loss mass.
Writes work/ag_cascade.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)

rows = {}
rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
base = {}
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank").reset_index(drop=True)
    if len(sub) < 2:
        continue
    rows[mid] = dict(ship=int(sub.is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0,
                     r1_key=str(sub.iloc[0].key), r2_key=str(sub.iloc[1].key),
                     r1_v=int(sub.iloc[0].v_rank), r2_v=int(sub.iloc[1].v_rank))
d = pd.DataFrame(rows).T

# join the two idea tables (already computed, keyed by mid)
vi = pd.read_csv(W / "ag_ideas_rows.csv", dtype={"mid": str}).set_index("mid")
po = pd.read_csv(W / "ag_pol_rows.csv", dtype={"mid": str}).set_index("mid")
d = d.join(vi[["view_primary"]], how="left").join(po[["primary"]].rename(columns={"primary": "pol_primary"}), how="left")
d["ship"] = d.ship.astype(int)
d["r2v"] = d.r2_v.astype(int)
d["fire1"] = d.r2v == 1
d["fire2"] = (~d.fire1) & d.view_primary.fillna(False)
d["fire3"] = (~d.fire1) & (~d.fire2) & d.pol_primary.fillna(False)
n = len(d)
print("n", n, "fires:", int(d.fire1.sum()), int(d.fire2.sum()), int(d.fire3.sum()))


def gain_of(fire):
    s = d.ship.values
    return np.where(fire & (s == 2), 0.5, 0.0) + np.where(fire & (s == 1), -0.5, 0.0)


def boot(v, m=10000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(m, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


rr0 = np.where(d.ship.values > 0, 1.0 / np.maximum(d.ship.values, 1), 0.0)
print(f"shipped MRR {rr0.mean():.5f}")
out = {"n": n, "shipped": float(rr0.mean()), "steps": []}
cum = np.zeros(n)
for name, fire in (("R1 engine-1 rank-1", d.fire1.values), ("R2 view majority", d.fire2.values),
                   ("R3 polarity views", d.fire3.values)):
    g = gain_of(fire)
    cum = cum + g
    lo, hi = boot(cum)
    Wn = int((fire & (d.ship.values == 2)).sum())
    Ln = int((fire & (d.ship.values == 1)).sum())
    print(f"  {name:22s} fires={int(fire.sum()):3d} W={Wn:3d} L={Ln:3d} "
          f"step={g.sum()/n:+.4f} cum={cum.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}] "
          f"MRR={rr0.mean()+cum.mean():.4f}")
    out["steps"].append(dict(rule=name, fires=int(fire.sum()), W=Wn, L=Ln, step=float(g.sum() / n),
                             cum=float(cum.mean()), ci=[lo, hi], mrr=float(rr0.mean() + cum.mean())))

l1 = 1.0 - rr0
l2 = 1.0 - (rr0 + cum)
print(f"\nloss: judged shipped {l1.mean():.4f} -> after cascade {l2.mean():.4f}")
print(f"residual share of the judged loss: {l2.mean()/l1.mean():.1%}")
out["residual_loss"] = float(l2.mean())
out["residual_share"] = float(l2.mean() / l1.mean())

# by construction: where does the residual sit?
d["new_ship"] = np.where(d.fire1 | d.fire2 | d.fire3, np.where(d.ship == 2, 1, np.where(d.ship == 1, 2, d.ship)), d.ship)
print("\nresidual rank histogram after the cascade:")
print(d.new_ship.value_counts().sort_index().to_string())
d.to_csv(W / "ag_cascade_rows.csv")
(W / "ag_cascade.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nsaved", W / "ag_cascade.json")
