"""Bucket decomposition of the leak-free v66 SIM run (694 molecules, 0.51x pipeline).

(a) absent / rank 0, (b) 2-5, (c) 6-25, (d) >25. Plus slices: sample source, class-1 flag,
ion mode (truth's train rows), same-formula window size (pool_meta, +-10 ppm).
Oracle gain per bucket = sum(1 - 1/rank)/N if every truth in the bucket were moved to rank 1.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
R = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/budget"
OUT.mkdir(parents=True, exist_ok=True)

S = pd.read_parquet(OUT / "sim_ranks.parquet")
T = pd.read_parquet(OUT / "sim_truth.parquet")
Rr = pd.read_parquet(OUT / "sim_rank_rows.parquet")

M = S.merge(T.drop(columns=[c for c in ("src", "cls1") if c in S.columns]), on=["mid", "shard"], how="left")
assert M.mid.nunique() == S.mid.nunique() == 694

# ---- bucket ------------------------------------------------------------------------------------
def bucket(r):
    if r <= 0:
        return "a_absent"
    if r == 1:
        return "rank1"
    if r <= 5:
        return "b_2_5"
    if r <= 25:
        return "c_6_25"
    return "d_gt25"

M["bucket"] = M["rank"].map(bucket)
M["rr"] = np.where(M["rank"] > 0, 1.0 / M["rank"].clip(lower=1), 0.0)
N = len(M)

# ---- ion mode: any negative-adduct row for the truth key ---------------------------------------
tr = pd.read_parquet(R / "data/train.parquet", columns=["inchikey14", "ionization_mode", "adduct"])
neg_keys = set(tr.inchikey14[tr.ionization_mode == "negative"].astype(str)) - set(tr.inchikey14[tr.ionization_mode == "positive"].astype(str))
pos_keys = set(tr.inchikey14[tr.ionization_mode == "positive"].astype(str)) - set(tr.inchikey14[tr.ionization_mode == "negative"].astype(str))
both_keys = neg_keys | pos_keys
M["mode"] = np.where(M.ik.astype(str).isin(neg_keys), "neg_only",
                     np.where(M.ik.astype(str).isin(pos_keys), "pos_only", "both"))

# ---- window size: same formula, +-10 ppm in the 710k candidate pool ----------------------------
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm = pm[pm.formula.notna() & pm["mass"].notna()]
idx = {}
for f, g in pm.groupby("formula", sort=False):
    idx[f] = np.sort(g["mass"].values.astype(np.float64))

def mass_of(smi):
    m = Chem.MolFromSmiles(str(smi))
    return ExactMolWt(m) if m is not None else np.nan

T2 = T.copy()
T2 = T2.merge(Rr.loc[Rr.is_truth == 1, ["mid", "shard", "formula"]].drop_duplicates(["mid", "shard"]),
              on=["mid", "shard"], how="left")
T2["m"] = [mass_of(s) for s in T2.smiles]
def window(row):
    a = idx.get(row.formula)
    if a is None or not np.isfinite(row.m):
        return np.nan
    tol = row.m * 10e-6
    lo = np.searchsorted(a, row.m - tol, "left")
    hi = np.searchsorted(a, row.m + tol, "right")
    return int(hi - lo)

T2["win"] = [window(r) for r in T2.itertuples()]
M = M.merge(T2[["mid", "shard", "formula", "m", "win"]], on=["mid", "shard"], how="left")
print("window stats:\n", M.win.describe().to_string())
print("missing mode:", int((M["mode"] == "unk").sum()), "missing win:", int(M.win.isna().sum()))


def table(col, order=None):
    g = M.groupby(col, dropna=False)
    rows = []
    for k, d in g:
        n = len(d)
        cur = d.rr.sum()
        orc = sum((1.0 - (1.0 / r if r > 0 else 0.0)) for r in d["rank"])
        rows.append(dict(key=k, n=n, share=n / N, mrr=d.rr.mean(), contrib=cur / N,
                         top1=(d["rank"] == 1).mean(), in25=(d["rank"] > 0).mean(),
                         oracle_gain=orc / N, oracle_per_mol=orc / max(1, n)))
    out = pd.DataFrame(rows)
    if order:
        out = out.set_index("key").reindex(order).reset_index()
    return out


def bucket_table(d, label):
    rows = []
    n = len(d)
    for b, g in d.groupby("bucket"):
        rows.append(dict(bucket=b, n=len(g), share_all=len(g) / n, mrr_contrib=g.rr.sum() / n,
                         oracle_if_rank1=sum(1 - (1 / r if r > 0 else 0) for r in g["rank"]) / n))
    return pd.DataFrame(rows).sort_values("bucket")


lines = []
lines.append(f"SIM molecules: {N} (v66 shards 0-5, leak-free: sim structures detrained)")
lines.append(f"MRR@25 {M.rr.mean():.4f} | rank1 {np.mean(M['rank'] == 1):.3f} | in top25 {np.mean(M['rank'] > 0):.3f} | "
             f"rank mean {M['rank'].mean():.2f}")
lines.append("")
lines.append("BUCKETS (share of all molecules; oracle gain = bucket fully re-ranked to rank 1)")
lines.append(bucket_table(M, "all").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
lines.append("")
lines.append("by sample src (lib = library val split, e180 = enveda-180 timsTOF, np = NP examples)")
lines.append(table("src", ["lib", "e180", "np"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
lines.append("")
lines.append("by class-1 flag (molecule keeps its other library spectra)")
lines.append(table("cls1").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
lines.append("")
lines.append("by ion mode of the truth (train rows)")
lines.append(table("mode", ["pos_only", "neg_only", "both"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
lines.append("")

M["winbin"] = pd.cut(M.win, [-1, 20, 60, 150, 10 ** 9], labels=["1-20", "21-60", "61-150", ">150"])
lines.append("by same-formula window size (+-10 ppm in the 710k pool)")
lines.append(table("winbin", ["1-20", "21-60", "61-150", ">150"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
lines.append("")

# bucket x slice crosstab (b/c mass = where the rank loss is)
for col in ("src", "mode", "winbin"):
    ct = M.pivot_table(index=col, columns="bucket", values="rr", aggfunc="size", fill_value=0)
    ct["n"] = ct.sum(axis=1)
    lines.append(f"bucket counts by {col}:")
    lines.append(ct.to_string())
    lines.append("")

# ---- what the rank 2-5 truths look like ---------------------------------------------------------
b = M[M.bucket == "b_2_5"]
print("\n=== b_2_5 bucket ===")
print("n", len(b), "rank counts", b["rank"].value_counts().sort_index().to_dict())
print("src", b.src.value_counts().to_dict(), "cls1", b.cls1.value_counts().to_dict(),
      "mode", b["mode"].value_counts().to_dict())
print("window quantiles", b.win.quantile([.25, .5, .75, .9]).round(0).to_dict())
print("share in windows >60:", float((b.win > 60).mean()), " vs all:", float((M.win > 60).mean()))
print("oracle gain if all b -> rank1:", float(sum(1 - 1 / r for r in b["rank"]) / N))

# truth row detail in rank_rows: does the truth carry a library score, and does rank-1 differ
tt = Rr[Rr.is_truth == 1].set_index(["mid", "shard"])
b_idx = b.set_index(["mid", "shard"])
lib_max = tt.loc[b_idx.index, "lib_max"].astype(float)
top1 = Rr[(Rr.final_rank == 1)].set_index(["mid", "shard"])
print("truth lib_max in b_2_5: median %.3f  >=0.78 %.3f" % (np.nanmedian(lib_max), np.nanmean(lib_max >= 0.78)))
print("rank-1 candidate lib_max in b_2_5: median %.3f" % np.nanmedian(top1.loc[b_idx.index, "lib_max"].astype(float)))

txt = "\n".join(lines)
(OUT / "bucket_tables.txt").write_text(txt + "\n", encoding="utf-8")
M.to_parquet(OUT / "sim_buckets.parquet", index=False)
print("\n" + txt)
