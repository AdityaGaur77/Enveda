"""AN_POPISO step 1: base rate of the popularity signal on the v69-fair judge.

Preregistered definitions (written before any rate was computed):
- Judge: work/out_v69-fair{0,1,2} rank_rows.parquet, 234 mids, shipped order = sub_rank 1..25.
- "rank 1 IS the truth" = the is_truth row of the mid has sub_rank == 1.
- Rival set for a mid = rows with sub_rank in 2..5 and formula == truth formula.
- "best same-formula candidate at ranks 2-5" (primary) = the rival with the highest popularity;
  secondary reading = the rival with the lowest sub_rank.
- Popularity = pool_popularity.csv 'pop' joined on the 14-char key (rank_rows' own pop column is null).
- A pair counts only when BOTH sides have a popularity value (an_iso75's 50/61 convention).
- Rate = P(pop(rank-1) > pop(rival)); ties reported separately.
- Miss-side mirror (same availability rule): among the an_iso75 population (truth at 2..25,
  r2_v != 1), P(pop(truth) > pop(shipped rank-1)).
- Halves: md5(mid) even = fit, odd = test (an_gate/an_swap convention).
"""
import hashlib
import json

import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


rk = pd.concat([pd.read_parquet(R + "/work/out_v69-fair%d/rank_rows.parquet" % k).assign(shard=k)
                for k in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
rk["key"] = rk.key.astype(str)

pop = pd.read_csv(R + "/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",
                  usecols=["inchikey14", "pop"]).drop_duplicates("inchikey14")
pmap = dict(zip(pop.inchikey14.astype(str), pop["pop"].astype(float)))
rk["p"] = rk.key.map(pmap)

rows_out = []
for mid, g in rk.groupby("mid"):
    g = g[g.sub_rank <= 25].sort_values("sub_rank")
    if not len(g):
        continue
    tr = g[g.is_truth == 1]
    if not len(tr):
        continue
    tr = tr.iloc[0]
    r1 = g.iloc[0]
    hit1 = int(tr.sub_rank == 1)
    rivals = g[(g.sub_rank.between(2, 5)) & (g.formula == tr.formula) & (g.is_truth == 0)]
    rec = dict(mid=mid, half=half_of(mid), hit1=hit1, t_rank=int(tr.sub_rank),
               t_pop=tr.p, r1_pop=r1.p, n_riv=len(rivals), r2_v=int(r1.v_rank))
    if len(rivals):
        rv = rivals.dropna(subset=["p"])
        rec["n_riv_pop"] = len(rv)
        if len(rv):
            bp = rv.sort_values("p", ascending=False).iloc[0]
            br = rv.sort_values("sub_rank").iloc[0]
            rec["best_rival_rank"] = int(bp.sub_rank)
            rec["best_rival_pop"] = float(bp.p)
            rec["top_rival_rank"] = int(br.sub_rank)
            rec["top_rival_pop"] = float(br.p)
    rows_out.append(rec)

df = pd.DataFrame(rows_out)
df.to_csv(R + "/analysis/deepseek/work/popiso_pairs.csv", index=False)

# ---------------- step 1: hit-side base rate --------------------------------
hit = df[df.hit1 == 1].copy()
hit["pair_pop"] = hit.best_rival_pop.notna() & hit.t_pop.notna()
hit["pair_pop_top"] = hit.top_rival_pop.notna() & hit.t_pop.notna()
print("=== judge, 234 mids ===")
print("truth at rank 1:", len(hit), "of", len(df))
print("hit mids with >=1 same-formula rival at 2-5:", int((hit.n_riv > 0).sum()),
      "| with pop on rival:", int((hit.n_riv_pop > 0).sum()),
      "| complete pop pairs:", int(hit.pair_pop.sum()))

sub = hit[hit.pair_pop]
tp = (sub.t_pop > sub.best_rival_pop).sum()
tt = (sub.t_pop == sub.best_rival_pop).sum()
lp = (sub.t_pop < sub.best_rival_pop).sum()
print(f"PRIMARY (rival = max-pop same-formula at 2-5): truth more popular {tp}/{len(sub)} "
      f"= {tp/len(sub):.3f} | ties {tt} | truth less popular {lp}")
lo = (sub.t_pop - sub.best_rival_pop)
print("  d_pop = pop(rank1 truth) - pop(rival): median %.3f  mean %.3f" % (lo.median(), lo.mean()))

sub2 = hit[hit.pair_pop_top]
tp2 = (sub2.t_pop > sub2.top_rival_pop).sum()
print(f"SECONDARY (rival = closest same-formula rival): truth more popular {tp2}/{len(sub2)} "
      f"= {tp2/len(sub2):.3f} | ties {(sub2.t_pop == sub2.top_rival_pop).sum()}")

for h in ("fit", "test"):
    s = sub[sub.half == h]
    w = int((s.t_pop > s.best_rival_pop).sum())
    print(f"  hit-side {h}: {w}/{len(s)} = {w/len(s):.3f}")

# ---------------- miss-side mirror (an_iso75 population) ---------------------
buck = pd.read_parquet(R + "/analysis/deepseek/work/ag_buckets2_rows.parquet")
sel = buck[(buck.bucket == "C_in_25_not_rank1") & (buck.r2_v != 1)]
mids75 = set(sel.mid.astype(str))
miss = df[df.mid.isin(mids75)].copy()
mp = miss.dropna(subset=["t_pop", "r1_pop"])
wm = int((mp.t_pop > mp.r1_pop).sum())
tm = int((mp.t_pop == mp.r1_pop).sum())
print(f"\nMISS side (iso75 population, truth vs shipped rank-1, both pop present): "
      f"{wm}/{len(mp)} = {wm/len(mp):.3f} | ties {tm}")
print("  (an_iso75 reported 50/61 with its own join; check:", wm, "of", len(mp), ")")

# same-formula restriction on the miss side, for a like-for-like read
samef = df[(df.mid.isin(mids75))].copy()
rk_t = rk[rk.mid.isin(mids75)]
sf = []
for mid in mids75:
    g = rk_t[rk_t.mid == mid]
    tr = g[g.is_truth == 1]
    if not len(g) or not len(tr):
        continue
    tr = tr.iloc[0]
    if tr.sub_rank != g.sub_rank.min() or g.sub_rank.min() != 1:
        r1 = g.sort_values("sub_rank").iloc[0]
        if r1.formula == tr.formula and pd.notna(tr.p) and pd.notna(r1.p):
            sf.append((mid, float(tr.p), float(r1.p)))
sf = pd.DataFrame(sf, columns=["mid", "t_pop", "r1_pop"])
wsf = int((sf.t_pop > sf.r1_pop).sum())
print(f"MISS side same-formula rank-1 only: {wsf}/{len(sf)} = {wsf/len(sf):.3f}")

json.dump(dict(
    hit_n=int(len(hit)), hit_with_rival=int((hit.n_riv > 0).sum()),
    hit_pairs=int(len(sub)), hit_truth_more=int(tp), hit_ties=int(tt),
    hit_truth_less=int(lp), hit_rate=round(tp / len(sub), 4),
    hit_rate_top_rival=round(tp2 / len(sub2), 4),
    fit_rate=round((sub[sub.half == "fit"].t_pop > sub[sub.half == "fit"].best_rival_pop).sum()
                   / (sub.half == "fit").sum(), 4),
    test_rate=round((sub[sub.half == "test"].t_pop > sub[sub.half == "test"].best_rival_pop).sum()
                    / (sub.half == "test").sum(), 4),
    miss_pairs=int(len(mp)), miss_truth_more=wm, miss_rate=round(wm / len(mp), 4),
    miss_sf_pairs=int(len(sf)), miss_sf_truth_more=wsf,
), open(R + "/analysis/deepseek/work/popiso_base.json", "w"), indent=1)
print("\nsaved work/popiso_pairs.csv, popiso_base.json")
