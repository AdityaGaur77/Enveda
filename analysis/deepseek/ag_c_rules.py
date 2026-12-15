"""Bucket-C, deployable-rule diagnostic: every rule uses only the shipped top-25 rows
(their observable channel ranks/scores), never the truth identity.

A rule fires on a molecule and swaps shipped ranks 1 and 2.
Gain = +0.5 when the truth was at shipped rank 2, -0.5 when it was at rank 1, 0 otherwise
(only ranks 1/2 change value under a 1<->2 swap).

Paired bootstrap over molecules, 10k, rng(0). Writes work/ag_c_rules.json + .txt.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)


def boot(v, n=10000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
meta = {}
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet",
                        columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz"])
    t["molecule_id"] = t.molecule_id.astype(str)
    for mid, g in t.groupby("molecule_id"):
        pol = "pos" if g.ionization_mode.astype(str).str.lower().str.startswith("pos").all() else (
            "neg" if g.ionization_mode.astype(str).str.lower().str.startswith("neg").all() else "both")
        meta[mid] = dict(pol=pol, n_spec=len(g), pmz=float(g.precursor_mz.iloc[0]),
                         adduct=str(g.adduct.mode().iloc[0]))

rows = []
lists = {"v_rank": [], "e_rank": [], "fused_rank": []}
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank").reset_index(drop=True)
    ship = int(sub.is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0
    r1, r2 = sub.iloc[0], sub.iloc[1]
    row = dict(mid=mid, ship=ship, n=len(g), **meta.get(mid, {}),
               r1_v=int(r1.v_rank), r1_e=int(r1.e_rank), r1_fr=int(r1.fused_rank),
               r2_v=int(r2.v_rank), r2_e=int(r2.e_rank), r2_fr=int(r2.fused_rank),
               r1_gl=float(r1.gl), r2_gl=float(r2.gl), r1_fs=float(r1.fused_score),
               r2_fs=float(r2.fused_score), r1_key=str(r1.key), r2_key=str(r2.key))
    rows.append(row)
    for ch in lists:
        r = sub[sub.is_truth == 1]
        if len(r):
            v = int(r.iloc[0][ch])
            lists[ch].append(1.0 / v if 0 < v <= 25 else 0.0)
        else:
            lists[ch].append(0.0)
df = pd.DataFrame(rows)
n = len(df)

print("channel-list MRR@25 on the judge (top-25 membership counted):")
for ch, v in lists.items():
    print(f"  as-written rank list {ch:10s}: {np.mean(v):.4f}")
ship_rr = np.where(df.ship.values > 0, 1.0 / np.maximum(df.ship.values, 1), 0.0)
print("shipped:", round(float(ship_rr.mean()), 4))
print("n =", n)


def rule_eval(name, mask, note=""):
    ship = df.ship.values
    fire = mask.values & (ship > 0)
    gain = np.where(fire & (ship == 2), 0.5, 0.0) + np.where(fire & (ship == 1), -0.5, 0.0)
    W = int((fire & (ship == 2)).sum())
    L = int((fire & (ship == 1)).sum())
    lo, hi = boot(gain)
    d = float(gain.mean())
    prec = W / (W + L) if W + L else float("nan")
    print(f"  {name:34s} fires={int(fire.sum()):3d} W={W:3d} L={L:3d} prec={prec:5.2f} "
          f"dMRR={d:+.4f} CI[{lo:+.4f},{hi:+.4f}] {note}")
    return dict(rule=name, fires=int(fire.sum()), W=W, L=L, d=float(d), ci=[lo, hi], note=note)


out = {"n": n, "rules": []}
print("\n== deployable 1<->2 swap rules (observable rows only)")
out["rules"].append(rule_eval("r2.v_rank==1", df.r2_v == 1, "engine-1 rank-1 sits at shipped 2"))
out["rules"].append(rule_eval("r2.v==1 & r1.v>=3", (df.r2_v == 1) & (df.r1_v >= 3), "fusion demoted it by >=2"))
out["rules"].append(rule_eval("r2.v==1 & r1.v>=3 & r2.vs GL", (df.r2_v == 1) & (df.r1_v >= 3) & (df.r2_gl > df.r1_gl), ""))
out["rules"].append(rule_eval("r2.gl>r1.gl", df.r2_gl > df.r1_gl, "GLACIER prefers shipped-2"))
out["rules"].append(rule_eval("r2.e_rank==1", df.r2_e == 1, "engine-2 rank-1 sits at shipped 2"))
out["rules"].append(rule_eval("r2.fused_rank==1", df.r2_fr == 1, "pre-rerank rank-1 demoted"))
out["rules"].append(rule_eval("vote>=2 of 4", ((df.r2_v == 1).astype(int) + (df.r2_e == 1).astype(int)
                                              + (df.r2_gl > df.r1_gl).astype(int) + (df.r2_fr == 1).astype(int)) >= 2, ""))
out["rules"].append(rule_eval("r2.v==1 & mass>500", (df.r2_v == 1) & (df.pmz > 500), "heavy only"))
out["rules"].append(rule_eval("r2.v==1 & neg", (df.r2_v == 1) & (df.pol == "neg"), "neg-only"))
out["rules"].append(rule_eval("r2.v==1 & both", (df.r2_v == 1) & (df.pol == "both"), "dual-mode"))

print("\n== slices of the primary rule r2.v_rank==1")
for col, vals in (("pol", ["pos", "both", "neg"]),):
    for v in vals:
        m = (df.r2_v == 1) & (df[col] == v)
        if m.sum():
            rule_eval(f"primary | {col}={v}", m)
for lo, hi, lbl in ((0, 300, "<300"), (300, 400, "300-400"), (400, 500, "400-500"),
                    (500, 600, "500-600"), (600, 2000, ">600")):
    m = (df.r2_v == 1) & (df.pmz >= lo) & (df.pmz < hi)
    if m.sum():
        rule_eval(f"primary | mass {lbl}", m)

print("\n== what the primary rule fires on, and where the rank-2 truth is NOT engine-1's rank-1")
c = df[df.ship >= 2]
print("  C total:", len(c))
print("  C where r2 row is engine-1 rank-1:", int((c.r2_v == 1).sum()))
print("  C where engine-1's rank-1 is not in the top-2 rows:", int(((c.r1_v > 1) & (c.r2_v > 1)).sum()))
print("  of those, truth at rank 2:", int(((c.r1_v > 1) & (c.r2_v > 1) & (c.ship == 2)).sum()))

# unconditional swap reference
g = np.where(df.ship.values == 2, 0.5, 0.0) + np.where(df.ship.values == 1, -0.5, 0.0)
lo, hi = boot(g)
print(f"\n  swap everywhere: dMRR={g.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

W.mkdir(parents=True, exist_ok=True)
df.to_csv(W / "ag_c_rules_rows.csv", index=False)
(W / "ag_c_rules.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nsaved", W / "ag_c_rules.json")
