"""TASK_AN_GOLD step 2 (final): bucket decomposition of the leak-free judge.

Judge = work/out_v69-fair{0,1,2}: 234 np molecules, engine-1 = FPNet A + newranker_npfree,
engine-2 = fair megayak FPNets, GLACIER/ICEBERG late z-fusion, shipped list = sub_rank<=25.

Nested buckets
  A absent_from_candidates : truth has no row in rank_rows.parquet
  B cut_before_25          : truth row exists, but the shipped list (sub_rank<=25) drops it
  C in_25_not_rank1        : truth shipped at rank >= 2
  D rank1
Loss = 1 - 1/ship_rank (A/B = 1.0). Bucket mass = mean loss over all 234 molecules.
CI = 10k molecule bootstrap (rng(0)) of the bucket mass indicator.

Slices (task): adduct (from the sim test spectra where present; the v69 COMP test.parquet is not
saved locally, so 119/234), polarity (eng1_rows f_n_pos/f_n_neg, all 234), target-mass bin
(eng1_rows f_target_mass, all 234), formula-known (truth formula among candidate formulas).
C is also split by the deployable sub-bucket r2.v_rank==1 (engine-1's rank-1 sits at shipped 2).

Writes work/ag_buckets2.json, work/ag_buckets2_rows.parquet.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
rng = np.random.default_rng(0)


def rr(r):
    return 1.0 / r if r and r > 0 else 0.0


def ci(ind, n=10000):
    v = np.asarray(ind, float)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = v[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


truth, ship = {}, {}
for k in (0, 1, 2):
    st = pd.read_csv(R / f"work/out_v69-fair{k}/sim_truth.csv")
    st["mid"] = st.mid.astype(str)
    for r in st.drop_duplicates("mid").itertuples(index=False):
        truth[r.mid] = str(r.key)
    sr = pd.read_csv(R / f"work/out_v69-fair{k}/sim_ranks.csv")
    sr["mid"] = sr.mid.astype(str)
    for r in sr.itertuples(index=False):
        ship[r.mid] = int(r.rank)

rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
e1 = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/eng1_rows.parquet",
                                columns=["mid", "f_n_pos", "f_n_neg", "f_target_mass"]).assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
e1["mid"] = e1.mid.astype(str)
mo = e1.groupby("mid")[["f_n_pos", "f_n_neg", "f_target_mass"]].first()

# adduct: only from the msgpt sim test files (119/234); everything else stays unknown
ad = {}
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet", columns=["molecule_id", "adduct"])
    t["molecule_id"] = t.molecule_id.astype(str)
    for mid, g in t.groupby("molecule_id"):
        ad[mid] = str(g.adduct.astype(str).mode().iloc[0])

d_form = {}
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet", columns=["molecule_id"])  # noqa: F841
ts = pd.read_parquet(R / "work/cache/train_structs.parquet")
key_formula = dict(zip(ts.inchikey14.astype(str), ts.formula.astype(str)))

rows = []
for mid, g in rk.groupby("mid"):
    if mid not in ship:
        continue
    tr_raw = g[g.is_truth == 1]
    has = len(tr_raw) > 0
    s = ship[mid]
    sub = g[g.sub_rank <= 25].sort_values("sub_rank")
    r1v = int(sub.iloc[0].v_rank) if len(sub) else 99
    r2v = int(sub.iloc[1].v_rank) if len(sub) > 1 else 99
    if not has:
        b = "A_absent_from_candidates"
    elif s == 0:
        b = "B_cut_before_25"
    elif s == 1:
        b = "D_rank1"
    else:
        b = "C_in_25_not_rank1"
    npos, nneg = int(mo.loc[mid, "f_n_pos"]), int(mo.loc[mid, "f_n_neg"])
    mass = float(mo.loc[mid, "f_target_mass"]) * 1000.0
    tf = key_formula.get(truth[mid], "")
    cand_f = set(g.formula.dropna().astype(str))
    rows.append(dict(mid=mid, bucket=b, ship=s, loss=1.0 - rr(s), rr=rr(s),
                     fused_rank=int(tr_raw.iloc[0].fused_rank) if has else -1,
                     sub_rank=int(tr_raw.iloc[0].sub_rank) if has else -1,
                     r1_v=r1v, r2_v=r2v, n=len(g),
                     pol=("pos_only" if nneg == 0 else "neg_only" if npos == 0 else "dual"),
                     mass=mass, mass_bin=pd.cut([mass], [0, 300, 400, 500, 600, 800, 2000],
                                                labels=["<300", "300-400", "400-500", "500-600",
                                                        "600-800", ">800"])[0],
                     adduct=ad.get(mid, "unknown"),
                     formula_known=int(tf in cand_f)))
df = pd.DataFrame(rows)
n = len(df)
mrr = float(df.rr.mean())
tot = float(df.loss.mean())
print("n=%d  MRR=%.5f  loss=%.5f  recall25=%.4f  rank1=%.4f" %
      (n, mrr, tot, float((df.ship > 0).mean()), float((df.ship == 1).mean())))
out = {"n": n, "mrr": round(mrr, 5), "loss": round(tot, 5),
       "recall25": round(float((df.ship > 0).mean()), 4), "rank1": round(float((df.ship == 1).mean()), 4),
       "buckets": {}}

print("\n== buckets")
order = ["A_absent_from_candidates", "B_cut_before_25", "C_in_25_not_rank1", "D_rank1"]
for b in order:
    g = df[df.bucket == b]
    if not len(g):
        print(f"{b:24s} n=0")
        out["buckets"][b] = dict(n=0)
        continue
    ind = np.where(df.bucket == b, df.loss.values, 0.0)
    lo, hi = ci(ind)
    m = float(ind.mean())
    print(f"{b:24s} n={len(g):3d} share={len(g)/n:6.1%} loss_mass={m:.4f} "
          f"share_of_loss={m/tot:6.1%} within={g.loss.mean():.4f} CI_mass[{lo:.4f},{hi:.4f}] "
          f"rank1={float((g.ship == 1).mean()):.1%}")
    out["buckets"][b] = dict(n=len(g), share=round(len(g) / n, 4), loss_mass=round(m, 5),
                             share_of_loss=round(m / tot, 4), within=round(float(g.loss.mean()), 4),
                             ci_mass=[round(lo, 4), round(hi, 4)],
                             rank1=round(float((g.ship == 1).mean()), 4))

c = df[df.bucket == "C_in_25_not_rank1"]
c1 = c[c.r2_v == 1]
c0 = c[c.r2_v != 1]
print(f"\n== C split by the deployable sub-bucket (rank-2 row is engine-1's rank 1)")
for nm, g in (("C & r2.v_rank==1", c1), ("C & no engine-1 rescue", c0)):
    ind = df.mid.isin(set(g.mid)).values * df.loss.values
    lo, hi = ci(ind)
    print(f"  {nm:26s} n={len(g):3d} loss_mass={ind.mean():.4f} share_of_loss={ind.mean()/tot:6.1%} "
          f"CI[{lo:.4f},{hi:.4f}]")
    out.setdefault("C_split", {})[nm] = dict(n=len(g), loss_mass=round(float(ind.mean()), 5),
                                             ci_mass=[round(lo, 4), round(hi, 4)])

print("\n== bucket x polarity (eng1_rows f_n_pos/f_n_neg)")
t = pd.crosstab(df.bucket, df.pol)
print(t.to_string())
out["bucket_x_pol"] = t.to_dict()

print("\n== bucket x mass bin (f_target_mass)")
t = pd.crosstab(df.bucket, df.mass_bin)
print(t.to_string())
out["bucket_x_mass"] = {k: {str(k2): int(v2) for k2, v2 in v.items()} for k, v in t.to_dict().items()}

print("\n== bucket x adduct (119/234 known)")
t = pd.crosstab(df.bucket, df.adduct)
print(t.to_string())
out["bucket_x_adduct"] = {k: {str(k2): int(v2) for k2, v2 in v.items()} for k, v in t.to_dict().items()}

print("\n== bucket x formula_known")
t = pd.crosstab(df.bucket, df.formula_known)
print(t.to_string())
out["bucket_x_formula_known"] = {k: {str(k2): int(v2) for k2, v2 in v.items()} for k, v in t.to_dict().items()}

print("\n== loss mass by slice (melded over all molecules in the slice), slices n>=8")
for col in ("pol", "mass_bin", "adduct"):
    print(f"\n-- {col}")
    out.setdefault("slices", {})[col] = {}
    for val, g in df.groupby(col, observed=True):
        if len(g) < 8:
            continue
        m = float(g.loss.mean()) * len(g) / n
        print(f"  {str(val):14s} n={len(g):3d} loss_mass={m:.4f} MRR={g.rr.mean():.4f} "
              f"rank1={float((g.ship == 1).mean()):5.1%} recall25={float((g.ship > 0).mean()):5.1%}")
        out["slices"][col][str(val)] = dict(n=len(g), loss_mass=round(m, 5), mrr=round(float(g.rr.mean()), 4),
                                            rank1=round(float((g.ship == 1).mean()), 4),
                                            recall25=round(float((g.ship > 0).mean()), 4))

print("\n== shipped rank histogram")
print(df.ship.value_counts().sort_index().to_string())
print("\n== B detail")
for r in df[df.bucket == "B_cut_before_25"].itertuples():
    print(f"  {r.mid} fused_rank={r.fused_rank} sub_rank={r.sub_rank} (pushed out by the late rerank)")
print("\n== C rank histogram")
print(c.ship.value_counts().sort_index().to_string())

df.to_parquet(W / "ag_buckets2_rows.parquet", index=False)
(W / "ag_buckets2.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print("\nsaved", W / "ag_buckets2.json")
