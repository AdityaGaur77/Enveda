"""TASK_AN_GOLD step 2 (v1, SUPERSEDED by ag_buckets2.py: the v1 polarity came from the msgpt sim test
files, which only cover 119/234 molecules, so 115 were mislabelled "both"). Kept for the bucket logic only.

Judge: work/out_v69-fair{0,1,2} (the only bench in the repo whose models held out the bench
identities: FPNet A + newranker_npfree + megayak fair engine-2). 234 np molecules.

Levels (nested):
  L0 store pool   : truth's InChIKey14 in work/cache/train_structs.parquet (the 710k pool lineage)
  L1 candidate rows: truth has a row in rank_rows.parquet (the generated list the rankers saw)
  L2 shipped 25   : truth in sim_ranks.csv at rank<=25  (sub_rank<=25)
Buckets:
  A absent_from_rows   (L1 fail)  -> split by L0: pool-gap vs generation-miss
  B cut_before_25      (L1 ok, L2 fail): truth row exists but sub_rank>25 / fused_rank>25
  C in_25_not_rank1    (L2 ok, rank>=2)
  D rank1 (loss 0)

Loss = 1 - 1/rank, per molecule. Bucket mass = mean over all molecules.
Slices: adduct, polarity, neutral-mass bin, formula-known (truth formula among the candidate
formulas), plus truth-rank histogram and channel-oracle.

Writes analysis/deepseek/work/ag_buckets.json + ag_buckets_rows.parquet, prints a table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
W.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)


def rr(rank):
    return 1.0 / rank if rank and rank > 0 else 0.0


def ci_mean(v, n_boot=10000, rng=RNG):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    b = v[idx].mean(axis=1)
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


# ---------------- load ----------------
truth = {}
ranks = {}
for k in (0, 1, 2):
    st = pd.read_csv(R / f"work/out_v69-fair{k}/sim_truth.csv")
    st["mid"] = st.mid.astype(str)
    for r in st.drop_duplicates("mid").itertuples(index=False):
        truth[r.mid] = dict(smiles=str(r.smiles), key=str(r.key), ik=str(r.ik), src=str(r.src), cls1=bool(r.cls1))
    sr = pd.read_csv(R / f"work/out_v69-fair{k}/sim_ranks.csv")
    sr["mid"] = sr.mid.astype(str)
    for r in sr.itertuples(index=False):
        ranks[r.mid] = int(r.rank)

rk = pd.concat([pd.read_parquet(R / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)

ts = pd.read_parquet(R / "work/cache/train_structs.parquet")
pool_keys = set(ts.inchikey14.astype(str))
key_mass = dict(zip(ts.inchikey14.astype(str), ts.mass.astype(float)))
key_formula = dict(zip(ts.inchikey14.astype(str), ts.formula.astype(str)))

# query spectra metadata (adduct / polarity / precursor of every spectrum of the molecule)
meta = {}
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet",
                        columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "instrument_type"])
    t["molecule_id"] = t.molecule_id.astype(str)
    for mid, g in t.groupby("molecule_id"):
        ad = g.adduct.mode().iloc[0]
        pol = "+" if (g.ionization_mode.astype(str).str.lower().str.startswith("pos")).any() else "-"
        meta[mid] = dict(adduct=str(ad), polarity=pol,
                         n_pos=int((g.ionization_mode.astype(str).str.lower().str.startswith("pos")).sum()),
                         n_neg=int((g.ionization_mode.astype(str).str.lower().str.startswith("neg")).sum()),
                         pmz=float(g.precursor_mz.iloc[0]),
                         n_spec=len(g), instrument=str(g.instrument_type.mode().iloc[0]))

rows = []
for mid, g in rk.groupby("mid"):
    if mid not in ranks:
        continue
    tr = truth[mid]
    g = g.copy()
    sub = g[g.sub_rank <= 25].sort_values("sub_rank")
    ship = [str(s) for s in sub.smiles]
    ship_rank = next((i + 1 for i, f in enumerate(sub.is_truth.tolist()) if int(f)), 0)
    if ship_rank == 0:
        ship_rank = ranks[mid] if ranks[mid] <= 25 else 0
    tr_rows = g[g.is_truth == 1]
    has_row = len(tr_rows) > 0
    fr = int(tr_rows.iloc[0].fused_rank) if has_row else 10 ** 6
    fir = int(tr_rows.iloc[0].final_rank) if has_row else 10 ** 6
    sr_ = int(tr_rows.iloc[0].sub_rank) if has_row else 10 ** 6
    # best channel rank for the truth row (within the candidate rows that exist)
    chan = {}
    if has_row:
        r0 = tr_rows.iloc[0]
        for c in ("v_rank", "e_rank", "pc_rank", "fused_rank", "final_rank", "sub_rank"):
            chan[c] = int(r0[c]) if pd.notna(r0[c]) else 99
    cand_formulas = set(g.formula.dropna().astype(str))
    truth_formula = key_formula.get(tr["key"], "")
    mass = key_mass.get(tr["key"], np.nan)
    # score margin: fused_score(rank1) - fused_score(truth) when both exist
    margin = np.nan
    if has_row:
        top = g[g.fused_rank == 1]
        if len(top):
            margin = float(top.iloc[0].fused_score) - float(tr_rows.iloc[0].fused_score)
    # oracle over observed channels (0 if absent)
    if has_row:
        oracle = min([chan.get("v_rank", 99), chan.get("e_rank", 99), chan.get("pc_rank", 99),
                      chan.get("fused_rank", 99), chan.get("final_rank", 99)])
        oracle = oracle if oracle <= 25 else 0
    else:
        oracle = 0
    rows.append(dict(mid=mid, src=tr["src"], key=tr["key"], in_pool=tr["key"] in pool_keys,
                     has_row=has_row, fused_rank=fr if has_row else -1, final_rank=fir if has_row else -1,
                     sub_rank=sr_ if has_row else -1, ship_rank=int(ship_rank), n_rows=len(g),
                     n_formulas=len(cand_formulas), truth_formula=truth_formula,
                     formula_known=int(truth_formula in cand_formulas),
                     truth_formula_in_cands=int(any(str(f).startswith(truth_formula) for f in cand_formulas)),
                     mass=mass, margin=margin, oracle_rank=int(oracle),
                     v_rank=chan.get("v_rank", 99), e_rank=chan.get("e_rank", 99), pc_rank=chan.get("pc_rank", 99),
                     **{k2: meta.get(mid, {}).get(k2) for k2 in
                        ("adduct", "polarity", "n_pos", "n_neg", "pmz", "n_spec", "instrument")}))
df = pd.DataFrame(rows)

# ---------------- buckets ----------------
def bucket(r):
    if not r.has_row:
        return "A_absent_from_rows"
    if r.ship_rank == 0:
        return "B_cut_before_25"
    if r.ship_rank >= 2:
        return "C_in_25_not_rank1"
    return "D_rank1"


df["bucket"] = df.apply(bucket, axis=1)
df["loss"] = [1.0 - rr(r.ship_rank) for r in df.itertuples()]
df["rr"] = [rr(r.ship_rank) for r in df.itertuples()]
df["mass_bin"] = pd.cut(df.mass, [0, 300, 400, 500, 600, 800, 2000],
                        labels=["<300", "300-400", "400-500", "500-600", "600-800", ">800"])
df["pol"] = np.where(df.n_neg == 0, "pos_only", np.where(df.n_pos == 0, "neg_only", "both"))
df["adduct_grp"] = df.adduct.fillna("?")

out = {}
n = len(df)
mrr = float(df.rr.mean())
out["overall"] = dict(n=n, mrr=round(mrr, 5), loss=round(1 - mrr, 5),
                      recall25=round(float((df.ship_rank > 0).mean()), 4),
                      rank1=round(float((df.ship_rank == 1).mean()), 4))
print(json.dumps(out["overall"]))

print("\n== buckets (n, share, loss mass = mean(1-1/rank) over all molecules, share of total loss)")
tot = 1 - mrr
for b, g in df.groupby("bucket"):
    m = float(g.loss.mean()) * len(g) / n
    lo, hi = ci_mean(g.loss.tolist())
    print(f"{b:22s} n={len(g):3d} share={len(g)/n:5.1%} loss_mass={m:.4f} "
          f"share_of_loss={m/tot:6.1%} within_mean_loss={g.loss.mean():.4f} CI[{lo:.4f},{hi:.4f}]")
    out.setdefault("buckets", {})[b] = dict(n=len(g), share=round(len(g) / n, 4),
                                            loss_mass=round(m, 5), share_of_loss=round(m / tot, 4),
                                            within_loss=round(float(g.loss.mean()), 4),
                                            ci=[round(lo, 4), round(hi, 4)])

print("\n== bucket x adduct")
tab = pd.crosstab(df.bucket, df.adduct_grp)
print(tab.to_string())
print("\n== bucket x polarity")
print(pd.crosstab(df.bucket, df.pol).to_string())
print("\n== bucket x mass bin")
print(pd.crosstab(df.bucket, df.mass_bin).to_string())
print("\n== bucket x formula_known")
print(pd.crosstab(df.bucket, df.formula_known).to_string())

print("\n== loss mass by slice (only slices with n>=8), computed over all molecules in slice")
for col in ("adduct_grp", "pol", "mass_bin", "formula_known"):
    print(f"\n-- {col}")
    for val, g in df.groupby(col, observed=True):
        if len(g) < 8:
            continue
        m = float(g.loss.mean()) * len(g) / n
        r1 = float((g.ship_rank == 1).mean())
        rec = float((g.ship_rank > 0).mean())
        print(f"  {str(val):12s} n={len(g):3d} loss_mass={m:.4f} MRR={g.rr.mean():.4f} rank1={r1:.1%} recall25={rec:.1%}")

# truth-rank histogram
print("\n== shipped rank histogram")
print(df.ship_rank.value_counts().sort_index().to_string())

print("\n== C: rank distribution and where the rank-1 margin sits")
c = df[df.bucket == "C_in_25_not_rank1"]
print("rank counts:", c.ship_rank.value_counts().sort_index().to_dict())
print("mean 1/rank:", round(float(c.rr.mean()), 4), "marginal 1/rank loss per molecule of C:",
      round(float((1 - c.rr).mean()), 4))
print("C with margin <=0.02 (near-tie to rank1):", int((c.margin.abs() <= 0.02).sum()), "/", len(c))
print("C where truth is rank 2:", int((c.ship_rank == 2).sum()),
      "| rank 3:", int((c.ship_rank == 3).sum()), "| 4-5:", int(c.ship_rank.between(4, 5).sum()))
print("C oracle_rank==1 (some channel had it at 1):", int((c.oracle_rank == 1).sum()), "/", len(c))

print("\n== A/B detail (absent-from-rows / cut)")
for r in df[df.bucket.isin(["A_absent_from_rows", "B_cut_before_25"])].itertuples():
    print(f"  {r.mid} {r.src} in_pool={r.in_pool} has_row={r.has_row} fused={r.fused_rank} "
          f"sub={r.sub_rank} ship={r.ship_rank} n_rows={r.n_rows}")

df.to_parquet(W / "ag_buckets_rows.parquet", index=False)
out["slices"] = {}
for col in ("adduct_grp", "pol", "mass_bin", "formula_known"):
    out["slices"][col] = {str(v): dict(n=int(len(g)), loss_mass=round(float(g.loss.mean()) * len(g) / n, 5),
                                       mrr=round(float(g.rr.mean()), 4),
                                       rank1=round(float((g.ship_rank == 1).mean()), 4),
                                       recall25=round(float((g.ship_rank > 0).mean()), 4))
                           for v, g in df.groupby(col, observed=True)}
out["C_detail"] = dict(rank_counts={str(k2): int(v) for k2, v in c.ship_rank.value_counts().items()},
                       near_tie=int((c.margin.abs() <= 0.02).sum()),
                       oracle_r1=int((c.oracle_rank == 1).sum()), n=len(c))
(W / "ag_buckets.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nsaved", W / "ag_buckets.json")
