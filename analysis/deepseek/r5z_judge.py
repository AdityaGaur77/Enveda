"""Lens Z on the v69-fair judge: when engine-1's rank-1 differs from the shipped rank 1,
does metadata (adduct, mode, n spectra, CE, mass) change who is right?"""
import hashlib
import glob
import os

import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


# ---- rank rows
parts = []
for p in sorted(glob.glob(R + "/work/out_v69-fair*/rank_rows.parquet")):
    d = pd.read_parquet(p)
    d["run"] = os.path.basename(os.path.dirname(p))
    parts.append(d)
rr = pd.concat(parts, ignore_index=True)
rr["mid"] = rr.mid.astype(str)
print("rank_rows", rr.shape, "runs", rr.run.nunique(), "mids", rr.mid.nunique())

# ---- metadata
meta = []
for p in sorted(glob.glob(R + "/work/msgpt/sim*_test.parquet")):
    d = pd.read_parquet(p)
    d["mid"] = d.molecule_id.astype(str)
    meta.append(d)
mt = pd.concat(meta, ignore_index=True)
mt["ce"] = pd.to_numeric(mt.collision_energy_ev, errors="coerce")
M = mt.groupby("mid").agg(n_spec=("spectrum_id", "nunique"), n_ce=("ce", "nunique"),
                         ce_max=("ce", "max"), prec=("precursor_mz", "median"),
                         pol=("ionization_mode", lambda s: "both" if s.nunique() > 1 else str(s.iloc[0]).lower()),
                         adduct=("adduct", lambda s: s.iloc[0] if s.nunique() == 1 else "mixed")).reset_index()
print("meta mids", len(M), M.pol.value_counts().to_dict(), "| adducts", M.adduct.value_counts().head(8).to_dict())

rows = []
for mid, g in rr.groupby("mid"):
    if len(g) < 2:
        continue
    ship = g[g.sub_rank == 1]
    e1 = g[g.v_rank == 1]
    if len(ship) != 1 or len(e1) != 1:
        continue
    s, e = ship.iloc[0], e1.iloc[0]
    if s.key == e.key:
        continue
    rows.append(dict(mid=mid, h=half(mid), e1_truth=int(e.is_truth == 1), ship_truth=int(s.is_truth == 1),
                     gl_best_truth=int(g.loc[g.gl.idxmax(), "is_truth"] == 1) if g.gl.notna().any() else np.nan,
                     lib_max=float(g.lib_max.max()) if g.lib_max.notna().any() else np.nan))
P = pd.DataFrame(rows).merge(M, on="mid", how="left")
P["mass_q"] = pd.qcut(P.prec, 4, labels=["Q1", "Q2", "Q3", "Q4"])
print(f"\nengine-1 vs shipped rank-1 disagreements: {len(P)}  P(e1 truth) {P.e1_truth.mean():.3f}  P(ship truth) {P.ship_truth.mean():.3f}")

def tab(col, minn=15):
    print(f"\n-- {col} --")
    print(f"  {'cell':14s}{'n':>4s}{'e1':>4s}{'ship':>5s}{'net':>5s}   fit(n,net)  test(n,net)")
    for val, g in P.groupby(col, observed=True):
        if len(g) < minn:
            continue
        f, t = g[g.h == "fit"], g[g.h == "test"]
        fmt = lambda x: f"({len(x):2d},{x.e1_truth.sum()-x.ship_truth.sum():+3d})"
        print(f"  {str(val):14s}{len(g):4d}{g.e1_truth.sum():4d}{g.ship_truth.sum():5d}{g.e1_truth.mean()-g.ship_truth.mean():+5.2f}   {fmt(f)}      {fmt(t)}")

for c in ["pol", "adduct", "n_spec", "mass_q"]:
    tab(c)
P["ce_band"] = pd.cut(P.ce_max, [-1, 0, 30, 60, 1e9], labels=["none", "<=30", "30-60", ">60"])
tab("ce_band")
