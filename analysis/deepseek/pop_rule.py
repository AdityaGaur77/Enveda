"""AN_POPISO steps 2+3: preregistered popularity-promotion rule on the judge, then bench_npc.

Preregistered BEFORE any rule number was computed (base-rate step already run in pop_base.py):

Rule (ONE parameter k):
- rival = the same-formula candidate at shipped ranks 2..5 with the highest popularity
  (popularity from pool_popularity.csv 'pop', 14-char key join; candidates without a pop
  value are not rivals);
- fire iff pop(rank-1) is present AND pop(rival) >= k * pop(rank-1);
- action: move the rival to rank 1, shift ranks 1..r-1 down one (board-faithful insertion).
- Signals used: popularity, shipped ranks, formula only. No gl/ice columns (memorised).

k grid {1.0, 1.5, 2.0, 3.0, 5.0}, frozen on the md5 fit half by the an_swap_main convention:
among k with fit-half precision W/(W+L) >= 0.75 pick max fit dMRR (tie -> smaller k);
if none qualifies, pick max fit dMRR outright and FLAG.

Metric: dMRR@25 = mean per-molecule delta of reciprocal rank (RR=1/r for r<=25 else 0) under
move-to-top vs the shipped order, over all 234 mids (judge) / the GL-covered population (bench).
The shipped top-25 has no sub_rank ties (verified in pop_probe2: 0 duplicated ranks in 1..25),
so the tie-averaged convention is vacuous here; ranks are explicit. Paired molecule bootstrap,
10k resamples, numpy rng(0), on the md5 test half (and the whole population, reported too).
W = fires where the promoted rival is the truth; L = fires where the truth ends strictly lower.

Bench (step 3): fused = z(sc) + z(gl ftA) + z(pop), desc, ties by smiles (an_swap_main
convention; reproduces HANDOFF 0.663). The SAME rule with the judge-frozen k is applied to the
fused order (transfer, no refit); the bench's own fit-half k is reported descriptively.
Popularity shortcut = ranking the same candidates by pop alone. Popularity strength inside the
fused score = MRR(fused) - MRR(fused without the z(pop) term).
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = r"C:/Users/adity/Downloads/Enveda"
GRID = [1.0, 1.5, 2.0, 3.0, 5.0]
MIN_PREC = 0.75


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def boot_ci(d, rng):
    d = np.asarray(d, float)
    n = len(d)
    idx = rng.integers(0, n, size=(10000, n))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def freeze_k(fit_rows):
    stats = []
    for k in GRID:
        d, nf, w, l = arm(fit_rows, k)
        prec = w / (w + l) if (w + l) else np.nan
        stats.append((float(np.mean(d)) if nf else 0.0, nf, w, l, prec, k))
    ok = [s for s in stats if np.isfinite(s[4]) and s[4] >= MIN_PREC and s[1] > 0]
    if ok:
        best = max(ok, key=lambda s: (s[0], -s[5]))
        rule = "precision>=0.75 then max fit dMRR, tie -> smaller k"
    else:
        best = max(stats, key=lambda s: (s[0], -s[5]))
        rule = "NO k met precision>=0.75; max fit dMRR (flagged)"
    return best, rule, stats


def arm(rows, k):
    d, w, l = [], 0, 0
    for r in rows:
        if not r["fire"](k):
            d.append(0.0)
            continue
        d.append(r["delta"])
        if r["win"]:
            w += 1
        if r["lose"]:
            l += 1
    return np.array(d), len([1 for r in rows if r["fire"](k)]), w, l


# ============================ JUDGE ==========================================
rk = pd.concat([pd.read_parquet(R + "/work/out_v69-fair%d/rank_rows.parquet" % kx).assign(shard=kx)
                for kx in (0, 1, 2)], ignore_index=True)
rk["mid"] = rk.mid.astype(str)
rk["key"] = rk.key.astype(str)
pop = pd.read_csv(R + "/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv",
                  usecols=["inchikey14", "pop"]).drop_duplicates("inchikey14")
pmap = dict(zip(pop.inchikey14.astype(str), pop["pop"].astype(float)))
rk["p"] = rk.key.map(pmap)

judge_rows = []
for mid, g in rk.groupby("mid"):
    g = g[g.sub_rank <= 25].sort_values("sub_rank")
    tr_all = rk[rk.mid == mid]
    tr = tr_all[tr_all.is_truth == 1].iloc[0]
    if not len(g):
        continue
    r1 = g.iloc[0]
    t_rank = int(tr.sub_rank) if tr.sub_rank <= 25 else None
    rivals = g[(g.sub_rank.between(2, 5)) & (g.formula == tr.formula)].dropna(subset=["p"])
    rec = dict(mid=mid, half=half_of(mid), t_rank=t_rank, n_list=len(g))
    if len(rivals) and pd.notna(r1.p):
        bp = rivals.sort_values(["p", "sub_rank"], ascending=[False, True]).iloc[0]
        r = int(bp.sub_rank)
        rec["fire_k"] = {k: bool(bp.p >= k * float(r1.p)) for k in GRID}
        rec["rival_rank"] = r
        # move-to-top delta for the truth, fixed (does not depend on k)
        if t_rank is None:
            rec["delta"] = 0.0
        elif t_rank == 1:
            rec["delta"] = 0.5 - 1.0
        elif t_rank == r:
            rec["delta"] = 1.0 - 1.0 / r
        elif t_rank < r:
            rec["delta"] = 1.0 / (t_rank + 1) - 1.0 / t_rank
        else:
            rec["delta"] = 0.0
        rec["win"] = (t_rank == r)
        rec["lose"] = (t_rank == 1) or (t_rank is not None and t_rank < r)
        judge_rows.append(rec)

for k in GRID:
    for rec in judge_rows:
        rec.setdefault("fire_k", {})
judge_rows = [dict(mid=r["mid"], half=r["half"], t_rank=r["t_rank"], rival_rank=r.get("rival_rank"),
                   fire=lambda kk, r=r: bool(r["fire_k"].get(kk, False)),
                   delta=r.get("delta", 0.0), win=r.get("win", False), lose=r.get("lose", False))
              for r in judge_rows if "fire_k" in r]
# population = all 234 mids (ag_c_rules convention): mids where the rule is undefined
# (no pop on rank-1 or no same-formula rival with pop at ranks 2-5) never fire, delta 0.
known = {r["mid"] for r in judge_rows}
for mid in set(rk.mid) - known:
    judge_rows.append(dict(mid=mid, half=half_of(mid), t_rank=None,
                           fire=lambda kk: False, delta=0.0, win=False, lose=False))
print("judge rule population:", len(judge_rows), "(undefined-for-rule mids counted as 0)")

best, rule, grid_stats = freeze_k(judge_rows)
kf = best[5]
print("=== JUDGE (234 mids, rank-1-right 93; rival = max-pop same-formula at ranks 2-5) ===")
print("k grid on the FIT half (selection before any test number):")
for dmrr, nf, w, l, prec, k in grid_stats:
    mark = "  <- FROZEN" if k == kf else ""
    print(f"  k {k:3.1f}: fires {nf:3d}  W {w:3d}  L {l:3d}  prec {'nan' if np.isnan(prec) else f'{prec:.2f}'}  fit dMRR {dmrr:+.5f}{mark}")
print(f"frozen k = {kf}  ({rule})")

out = dict(k=kf, rule=rule, judge_grid=[dict(k=s[5], fires=s[1], W=s[2], L=s[3],
                                             prec=None if np.isnan(s[4]) else round(s[4], 3),
                                             fit_dMRR=round(s[0], 5)) for s in grid_stats])
for name, rows_ in (("test", [r for r in judge_rows if r["half"] == "test"]),
                    ("all", judge_rows)):
    d, nf, w, l = arm(rows_, kf)
    rng = np.random.default_rng(0)
    mean, lo, hi = boot_ci(d, rng)
    out["judge_" + name] = dict(fires=nf, W=w, L=l, dMRR=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5), n=len(rows_))
    print(f"  {name:4s}: fires {nf}  W {w}  L {l}  dMRR {mean:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]  (n={len(rows_)})")
print("  test-half curve (descriptive, selection used the fit half only):")
for k in GRID:
    d, nf, w, l = arm([r for r in judge_rows if r["half"] == "test"], k)
    rng = np.random.default_rng(0)
    mean, lo, hi = boot_ci(d, rng)
    print(f"    k {k:3.1f}: fires {nf:3d}  W {w:3d}  L {l:3d}  dMRR {mean:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]")

# ---- diagnostics: overlap with the an_gold engine-1 rank-1 rule + fire shapes ----
pop_fires = {r["mid"] for r in judge_rows if r["fire"](kf)}
e1_fires = set()
fire_ranks = {}
loss_at1 = loss_shift = 0
for mid, g in rk.groupby("mid"):
    g = g[g.sub_rank <= 25].sort_values("sub_rank")
    if not len(g):
        continue
    if len(g) > 1 and int(g.iloc[1].v_rank) == 1:
        e1_fires.add(mid)
    if mid not in pop_fires:
        continue
    rec = next(r for r in judge_rows if r["mid"] == mid)
    rr = rec.get("rival_rank")
    fire_ranks[rr] = fire_ranks.get(rr, 0) + 1
    if rec["lose"]:
        if rec["t_rank"] == 1:
            loss_at1 += 1
        else:
            loss_shift += 1
print("fires:", len(pop_fires), "| rival rank at fire:", dict(sorted(fire_ranks.items())),
      "| losses: truth demoted from rank1", loss_at1, ", truth shifted down", loss_shift)
print("overlap with an_gold engine-1 rule (fires on both halves):", len(pop_fires & e1_fires),
      "of", len(pop_fires), "| engine-1-only:", len(e1_fires - pop_fires), "| pop-only:", len(pop_fires - e1_fires))
# marginal value of the pop rule on top of the engine-1 rule (both applied, engine-1 first)
both = 0.0
for r in judge_rows:
    d = 0.0
    if r["mid"] in e1_fires and r["t_rank"] == 2:
        d = 0.5
    elif r["mid"] in e1_fires and r["t_rank"] == 1:
        d = -0.5
    if r["fire"](kf):
        d = r["delta"]
    both += d
d1, nf1, w1, l1 = arm(judge_rows, kf)
print("dMRR pop rule alone %.5f | engine-1 rule alone (an_gold: +0.0876) | both stacked %.5f" % (
    float(np.mean(d1)), both / len(judge_rows)))
out["judge_diag"] = dict(rival_ranks={str(k): v for k, v in sorted(fire_ranks.items())},
                         loss_at1=loss_at1, loss_shift=loss_shift,
                         overlap_e1=len(pop_fires & e1_fires), pop_only=len(pop_fires - e1_fires),
                         stacked_dMRR=round(both / len(judge_rows), 5))

# ============================ BENCH ==========================================
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

D = R + "/work/r1bench"
bench = json.load(open(D + "/bench_npc.json"))
nn = json.load(open(D + "/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(D + "/scores_glacier_ftA_bench_npc.json"))

_fm = {}
def form_of(smi):
    if smi not in _fm:
        m = Chem.MolFromSmiles(smi)
        _fm[smi] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
    return _fm[smi]

bench_rows = []
bench_pop_rows = []
mrr_fused, mrr_nopop, mrr_pop, mrr_pop_cov = [], [], [], []
for m in bench:
    s = nn.get(m["mid"])
    if not s:
        continue
    gm = gl.get(m["mid"]) or {}
    cs = [c for c in m["cands"] if c["key"] in s]
    if len(cs) < 2 or not any(c["truth"] for c in cs):
        continue
    smis = [c["smiles"] for c in cs]
    tform = form_of(m["truth_smiles"])
    cforms = [form_of(x) for x in smis]
    sc = np.array([s[c["key"]][2] for c in cs], float)
    popv = np.array([c["pop"] for c in cs], float)
    truth_i = next(i for i, c in enumerate(cs) if c["truth"])
    has_gl = bool(gm)
    if has_gl:
        glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
        if np.isfinite(glv).any():
            glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
        else:
            has_gl = False
    if has_gl:
        fused = z(sc) + z(glf) + z(popv)
        fused_nopop = z(sc) + z(glf)
    order_f = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i])) if has_gl else None
    order_np = sorted(range(len(cs)), key=lambda i: (-fused_nopop[i], smis[i])) if has_gl else None
    order_p = sorted(range(len(cs)), key=lambda i: (-popv[i], smis[i]))
    tr_f = order_f.index(truth_i) + 1 if has_gl else None
    tr_np = order_np.index(truth_i) + 1 if has_gl else None
    tr_p = order_p.index(truth_i) + 1
    mrr_pop.append(1.0 / tr_p if tr_p <= 25 else 0.0)
    if has_gl:
        mrr_fused.append(1.0 / tr_f if tr_f <= 25 else 0.0)
        mrr_nopop.append(1.0 / tr_np if tr_np <= 25 else 0.0)
    if has_gl and tr_f is not None:
        r1 = order_f[0]
        rivals = [i for i in order_f[1:5] if cforms[i] == tform]
        rec = dict(mid=m["mid"], half=half_of(m["mid"]), t_rank=tr_f, p1=float(popv[r1]))
        if rivals and pd.notna(popv[r1]):
            bp = max(rivals, key=lambda i: (popv[i], -order_f.index(i)))
            r = order_f.index(bp) + 1
            rec["fire_k"] = {k: bool(popv[bp] >= k * float(popv[r1])) for k in GRID}
            rec["rival_rank"] = r
            if tr_f == 1:
                rec["delta"] = -0.5
            elif tr_f == r:
                rec["delta"] = 1.0 - 1.0 / r
            elif tr_f < r:
                rec["delta"] = 1.0 / (tr_f + 1) - 1.0 / tr_f
            else:
                rec["delta"] = 0.0
            rec["win"] = (tr_f == r)
            rec["lose"] = (tr_f == 1) or (tr_f < r)
            bench_rows.append(rec)
        # miss-side mirror for the bench base rate
        if tr_f != 1:
            bench_pop_rows.append(dict(hit=0, t_pop=float(popv[truth_i]), r1_pop=float(popv[r1])))
        else:
            br = max([i for i in order_f[1:5] if cforms[i] == tform], key=lambda i: popv[i], default=None)
            if br is not None:
                bench_pop_rows.append(dict(hit=1, t_pop=float(popv[truth_i]), r1_pop=float(popv[br])))

print(f"\n=== BENCH (nn-covered {sum(1 for m in bench if m['mid'] in nn)}, "
      f"GL-covered rule population n={sum(1 for r in bench_rows) + 0}) ===")
print("HANDOFF reproduction check: fused MRR@25 (ftA) = %.4f (expect ~0.663), no-pop = %.4f, "
      "pop-only = %.4f (all 1016), pop-only covered = %.4f" % (
          np.mean(mrr_fused), np.mean(mrr_nopop), np.mean(mrr_pop),
          np.mean([m for m, has in zip(mrr_pop, [True] * len(mrr_pop))]) if mrr_pop else float("nan")))

brows = [dict(mid=r["mid"], half=r["half"], t_rank=r["t_rank"],
              fire=lambda kk, r=r: bool(r["fire_k"].get(kk, False)),
              delta=r["delta"], win=r["win"], lose=r["lose"])
         for r in bench_rows if "fire_k" in r]

bb = pd.DataFrame(bench_pop_rows)
h1 = bb[(bb.hit == 1) & bb.t_pop.notna() & bb.r1_pop.notna()]
m1 = bb[(bb.hit == 0) & bb.t_pop.notna() & bb.r1_pop.notna()]
print("bench base rate: hit-side rank1 more popular %d/%d = %.3f | miss-side truth more popular %d/%d = %.3f" % (
    int((h1.t_pop > h1.r1_pop).sum()), len(h1), (h1.t_pop > h1.r1_pop).mean(),
    int((m1.t_pop > m1.r1_pop).sum()), len(m1), (m1.t_pop > m1.r1_pop).mean()))

bbest, brule, bgrid = freeze_k(brows)
print("bench own fit-half grid (DESCRIPTIVE only - the transfer k comes from the judge):")
for dmrr, nf, w, l, prec, k in bgrid:
    print(f"  k {k:3.1f}: fires {nf:3d}  W {w:3d}  L {l:3d}  prec {'nan' if np.isnan(prec) else f'{prec:.2f}'}  fit dMRR {dmrr:+.5f}")
print(f"bench own fit-half k would be {bbest[5]} ({brule})")

out["bench_own_k"] = bbest[5]
for name, rows_ in (("test", [r for r in brows if r["half"] == "test"]), ("all", brows)):
    d, nf, w, l = arm(rows_, kf)
    rng = np.random.default_rng(0)
    mean, lo, hi = boot_ci(d, rng)
    out["bench_" + name] = dict(fires=nf, W=w, L=l, dMRR=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5), n=len(rows_))
    print(f"  transfer k={kf} {name:4s}: fires {nf}  W {w}  L {l}  dMRR {mean:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]  (n={len(rows_)})")
d, nf, w, l = arm(brows, bbest[5])
rng = np.random.default_rng(0)
mean, lo, hi = boot_ci(d, rng)
out["bench_own_k_all"] = dict(fires=nf, W=w, L=l, dMRR=round(mean, 5), lo=round(lo, 5), hi=round(hi, 5))
print(f"  bench own k={bbest[5]} all: fires {nf}  W {w}  L {l}  dMRR {mean:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]")
out["bench_mrr"] = dict(fused=round(float(np.mean(mrr_fused)), 4), nopop=round(float(np.mean(mrr_nopop)), 4),
                        pop_all1016=round(float(np.mean(mrr_pop)), 4))
json.dump(out, open(R + "/analysis/deepseek/work/popiso_rule.json", "w"), indent=1)
print("\nsaved work/popiso_rule.json")
