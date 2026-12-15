"""Diagnostic for bucket C: which channel already prefers the rank-2/3 truth, and what a
1<->2 swap rule would score. Prints only; writes work/ag_c_diag.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)


def ci(v, n=10000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
rows = []
for mid, g in rk.groupby("mid"):
    sub = g[g.sub_rank <= 25].sort_values("sub_rank")
    if not len(sub):
        continue
    t = sub[sub.is_truth == 1]
    ship_rank = int(sub.reset_index(drop=True).is_truth.values.argmax() + 1) if (sub.is_truth == 1).any() else 0
    r1 = sub.iloc[0]
    tr = t.iloc[0] if len(t) else None
    row = dict(mid=mid, ship_rank=ship_rank, n_cand=len(g),
               r1_key=str(r1.key), r1_v=int(r1.v_rank), r1_e=int(r1.e_rank), r1_pc=int(r1.pc_rank),
               r1_gl=float(r1.gl) if pd.notna(r1.gl) else np.nan,
               r1_ice=float(r1.ice) if pd.notna(r1.ice) else np.nan,
               r1_fused=float(r1.fused_score), r1_fr=int(r1.fused_rank),
               r1_formula=str(r1.formula))
    if tr is not None:
        row.update(t_v=int(tr.v_rank), t_e=int(tr.e_rank), t_pc=int(tr.pc_rank),
                   t_gl=float(tr.gl) if pd.notna(tr.gl) else np.nan,
                   t_ice=float(tr.ice) if pd.notna(tr.ice) else np.nan,
                   t_fused=float(tr.fused_score), t_fr=int(tr.fused_rank),
                   t_formula=str(tr.formula), t_sub=int(tr.sub_rank))
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(W / "ag_c_diag.csv", index=False)

c = df[df.ship_rank >= 2]
n = len(df)
print("n", n, "C", len(c))
print("\nchannel rank of truth within C (counts):")
for col in ("t_v", "t_e", "t_pc", "t_fr", "t_sub"):
    print(f"  {col}: ==1 {int((c[col]==1).sum())}  <=2 {int((c[col]<=2).sum())}  <=5 {int((c[col]<=5).sum())}  >25/99 {int((c[col]>25).sum())}")

print("\nrank-1 candidate's own channel ranks, C only:")
for col in ("r1_v", "r1_e", "r1_pc", "r1_fr"):
    print(f"  {col}: ==1 {int((c[col]==1).sum())}  >1 {int((c[col]>1).sum())}  >25/99 {int((c[col]>25).sum())}")

print("\nrank-2 subset (n=%d) channel facts:" % int((c.ship_rank == 2).sum()))
c2 = c[c.ship_rank == 2]
for col in ("t_v", "t_e", "t_pc", "t_fr"):
    print(f"  truth {col}==1: {int((c2[col]==1).sum())}/{len(c2)}")
print("  rank1 v_rank>1:", int((c2.r1_v > 1).sum()), " rank1 e_rank>1:", int((c2.r1_e > 1).sum()))
print("  truth gl > rank1 gl:", int((c2.t_gl > c2.r1_gl).sum()))
print("  truth ice > rank1 ice:", int((c2.t_ice > c2.r1_ice).sum()))
print("  truth fused_score > rank1 fused_score:", int((c2.t_fused > c2.r1_fused).sum()))
print("  f_native: rank1 & truth same formula:", int((c2.t_formula == c2.r1_formula).sum()))

# ---- swap 1<->2 rules -------------------------------------------------------
def swap_eval(mask, label):
    """swap rank1 with rank2 on masked molecules; gain = +0.5 if truth was rank2, -0.5 if truth was rank1."""
    ship = df.ship_rank.values.copy()
    r2_is_truth = (ship == 2)
    fire = mask.values & (ship > 0)
    gain = np.where(fire & r2_is_truth, 0.5, 0.0) + np.where(fire & (ship == 1), -0.5, 0.0)
    succ = int((fire & r2_is_truth).sum())
    fail = int((fire & (ship == 1)).sum())
    print(f"{label:28s} fires={int(fire.sum()):3d} W={succ:3d} L={fail:3d} "
          f"dMRR={gain.sum()/len(df):+.4f} CI[{ci(gain)[0]:+.4f},{ci(gain)[1]:+.4f}]")
    return gain.sum() / len(df), ci(gain)


print("\n== unconditional 1<->2 swap (reference):")
swap_eval(pd.Series(True, index=df.index), "swap everywhere")

print("\n== single-signal rules (frozen, no tuning):")
swap_eval(df.t_v == 1, "truth v_rank==1")
swap_eval((df.t_v == 1) & (df.r1_v > 1), "truth v_rank==1 & r1 v>1")
swap_eval((df.t_v == 1) & (df.r1_v > 1) & (df.r1_e > 1), "above & r1 e>1")
swap_eval(df.t_e == 1, "truth e_rank==1")
swap_eval(df.t_gl > df.r1_gl, "truth gl > r1 gl")
swap_eval(df.t_fused > df.r1_fused, "truth fused > r1 fused (sanity)")
swap_eval((df.t_v == 1) & (df.t_e == 1), "truth v==1 & e==1")
swap_eval((df.t_v == 1) & (df.t_gl > df.r1_gl), "truth v==1 & gl>r1")

# channel-vote rule: majority of available channels (v,e,gl,ice) prefer truth
votes = ((df.t_v == 1).astype(int) + (df.t_e == 1).astype(int)
         + (df.t_gl > df.r1_gl).astype(int) + (df.t_ice > df.r1_ice).astype(int))
swap_eval(votes >= 2, "majority 2/4 channels")
swap_eval(votes >= 3, "majority 3/4 channels")
print("\nrow file:", W / "ag_c_diag.csv")
