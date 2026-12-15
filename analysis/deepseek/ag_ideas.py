"""Cheap diagnostics for the two non-safe bucket-C ideas (pre-registered before running).

Judge: work/out_v69-fair{0,1,2} (234 np molecules, shipped top-25 = sub_rank).

Every rule only sees the shipped top-25 rows and/or the engine's own per-candidate
view ranks; never the truth identity. A rule swaps shipped ranks 1 and 2.
Gain +0.5 if truth was at shipped 2, -0.5 if at shipped 1, else 0.

Idea 2 (VIEW-CONSENSUS): the engine keeps several independent model views
(f_model_views__*_rank, f_fz_rank, f_fragnet__fn_rank). Primary, frozen now:
  swap iff the rank-2 row wins a strict majority of the view-ranks where both
  rows are ranked (ties/99 dropped) and wins at least 3 views.
Secondary: swap iff median view-rank(r2) < median view-rank(r1).
Idea 3 (TRANSDUCTIVE DECOY FREQUENCY): count how many of the judge's molecules
have each key as shipped rank 1. Primary, frozen now: swap iff count[r1] >= 3
and count[r1] >= 2*count[r2]. Secondary: count[r1] > count[r2].

Report W/L, dMRR, 95% CI (paired molecule bootstrap 10k rng(0)), and both
md5-parity halves. Writes work/ag_ideas.json.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)
VIEW_COLS = ["f_model_views__fzA_rank", "f_model_views__fzB_rank", "f_model_views__fzD_rank",
             "f_model_views__blk_ap_rank", "f_model_views__blk_ecfp4_rank",
             "f_model_views__blk_ecfp6_rank", "f_model_views__blk_fcfp4_rank",
             "f_model_views__blk_maccs_rank", "f_model_views__blk_rdk6_rank",
             "f_model_views__blk_tt_rank", "f_fz_rank", "f_fragnet__fn_rank"]


def boot(v, n=10000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
e = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/eng1_rows.parquet",
                               columns=["mid", "key"] + VIEW_COLS).assign(shard=k)
               for k in (0, 1, 2)], ignore_index=True)
e["mid"] = e.mid.astype(str)
e = e.drop_duplicates(["mid", "key"])
views = e.set_index(["mid", "key"])[VIEW_COLS]

rows = []
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank").reset_index(drop=True)
    ship = int(sub.is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0
    if len(sub) < 2:
        continue
    r1, r2 = sub.iloc[0], sub.iloc[1]
    row = dict(mid=mid, ship=ship, r1_key=str(r1.key), r2_key=str(r2.key),
               half="fit" if int(hashlib.md5(mid.encode()).hexdigest(), 16) % 2 == 0 else "test")
    for tag, r in (("r1", r1), ("r2", r2)):
        try:
            v = views.loc[(mid, str(r.key))].values.astype(float)
        except KeyError:
            v = np.full(len(VIEW_COLS), np.nan)
        row[f"{tag}_views"] = v.tolist()
    rows.append(row)
df = pd.DataFrame(rows)
n = len(df)


def view_rule(r, primary=True):
    a, b = np.array(r.r1_views, float), np.array(r.r2_views, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a < 99) & (b < 99)
    if ok.sum() < 3:
        return False
    a, b = a[ok], b[ok]
    if primary:
        wins = int((b < a).sum())
        return wins >= 3 and wins * 2 > len(a)
    return float(np.median(b)) < float(np.median(a))


df["view_primary"] = df.apply(view_rule, axis=1)
df["view_median"] = df.apply(lambda r: view_rule(r, primary=False), axis=1)

# transductive rank-1 frequency over the judge (uses only the shipped lists)
cnt = df.r1_key.value_counts()
df["cnt_r1"] = df.r1_key.map(cnt).fillna(0).astype(int)
df["cnt_r2"] = df.r2_key.map(cnt).fillna(0).astype(int)
df["decoy_primary"] = (df.cnt_r1 >= 3) & (df.cnt_r1 >= 2 * df.cnt_r2)
df["decoy_secondary"] = df.cnt_r1 > df.cnt_r2

out = {"n": n, "ideas": {}}


def ev(name, mask, sub=None):
    d = df if sub is None else df[sub]
    m = mask.reindex(d.index).fillna(False).values.astype(bool) & (d.ship.values > 0)
    gain = np.where(m & (d.ship.values == 2), 0.5, 0.0) + np.where(m & (d.ship.values == 1), -0.5, 0.0)
    Wn, Ln = int((m & (d.ship.values == 2)).sum()), int((m & (d.ship.values == 1)).sum())
    lo, hi = boot(gain)
    print(f"  {name:32s} n={len(d):3d} fires={int(m.sum()):3d} W={Wn:3d} L={Ln:3d} "
          f"prec={(Wn/(Wn+Ln) if Wn+Ln else float('nan')):5.2f} dMRR={gain.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")
    return dict(n=len(d), fires=int(m.sum()), W=Wn, L=Ln,
                d=float(gain.mean()), ci=[lo, hi])


print("== idea 2: view-consensus 1<->2 swap")
out["ideas"]["view_primary_all"] = ev("view primary (all)", df.view_primary)
out["ideas"]["view_primary_fit"] = ev("view primary (fit half)", df.view_primary, df.half == "fit")
out["ideas"]["view_primary_test"] = ev("view primary (test half)", df.view_primary, df.half == "test")
out["ideas"]["view_median_all"] = ev("view median (all)", df.view_median)
out["ideas"]["view_median_test"] = ev("view median (test)", df.view_median, df.half == "test")

print("\n== idea 3: transductive decoy frequency")
out["ideas"]["decoy_primary_all"] = ev("decoy primary (all)", df.decoy_primary)
out["ideas"]["decoy_primary_fit"] = ev("decoy primary (fit)", df.decoy_primary, df.half == "fit")
out["ideas"]["decoy_primary_test"] = ev("decoy primary (test)", df.decoy_primary, df.half == "test")
out["ideas"]["decoy_secondary_all"] = ev("decoy secondary (all)", df.decoy_secondary)

print("\n== how often is the shipped rank 1 a repeated hub?")
print("  distinct rank-1 keys:", df.r1_key.nunique(), "of", n)
print("  count distribution of rank-1 keys:", cnt.value_counts().sort_index().to_dict())
print("  molecules whose rank-1 key appears >=3 times:", int((df.cnt_r1 >= 3).sum()))

print("\n== overlap of rules with the safe rule (r2.v_rank==1)")
rk["mid"] = rk.mid.astype(str)
v1 = {}
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank")
    v1[mid] = (int(sub.iloc[1].v_rank) == 1) if len(sub) > 1 else False
safe = df.mid.map(v1).fillna(False)
for nm in ("view_primary", "view_median", "decoy_primary", "decoy_secondary"):
    print(f"  {nm:16s} fires={int(df[nm].sum()):3d} also safe={int((df[nm] & safe).sum()):3d} "
          f"only-this={int((df[nm] & ~safe).sum()):3d}")

df.drop(columns=["r1_views", "r2_views"]).to_csv(W / "ag_ideas_rows.csv", index=False)
(W / "ag_ideas.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nsaved", W / "ag_ideas.json")
