"""AN-SLOTS step 4: confidence-gated slot rules, computed analytically from the saved per-molecule rows.

The merge is a pure re-indexing: the j-th inserted candidate lands at output rank positions[j-1], and the
base element with base rank b lands at the b-th output rank that is not one of the insert slots.  So the
truth's final rank is a function of (base_rank, positions) alone, and the analogue bench's contribution is
a function of (truth's analogue rank, positions) alone -- no retrieval has to be re-run.

Two instruments:
  * analog bench (100 x 3 scenarios): weak base (base top-1 ~0.02), so it measures the BENEFIT side.
  * v66 SIM (690 with a real shipped final-25 list): strong base (top-1 0.546), truth always present, so it
    measures the COST side exactly.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897

SHIPPED = (2, 4, 6, 8, 10)
RULES = {
    "shipped5": (2, 4, 6, 8, 10),
    "slots3": (2, 4, 6),
    "slots2": (2, 4),
    "slots1": (2,),
    "rank1_13579": (1, 3, 5, 7, 9),
    "rank1_12468": (1, 2, 4, 6, 8),
}


def kth_non_slot(b, pos):
    """0-based base index b (0 = base rank 1) -> 1-based output rank, capped at 25 (0 = fell out)."""
    if b is None or not np.isfinite(b) or b < 0:
        return 0
    need = int(b)
    rank = 0
    got = -1
    pset = set(pos)
    while rank < 60:
        rank += 1
        if rank in pset:
            continue
        got += 1
        if got == need:
            return rank if rank <= 25 else 0
    return 0


def contrib_base(base_rank, pos):
    """MRR contribution of a truth that is a member of the base list (SIM)."""
    if not (1 <= base_rank <= 25):
        return 0.0
    r = kth_non_slot(base_rank - 1, pos)
    return 1.0 / r if r else 0.0


def contrib_new(rank_amax, pos):
    """MRR contribution when the truth is inserted at analogue rank rank_amax (bench)."""
    if not (1 <= rank_amax <= len(pos)):
        return 0.0
    return 1.0 / pos[int(rank_amax) - 1]


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = rng.integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    return float(a.mean() - b.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def bench(scen="warm"):
    df = pd.DataFrame(json.loads((W / {"warm": "analog_deployed_w4.json",
                                       "cold": "an_cold_enveda.json",
                                       "colder": "an_cold2.json"}[scen]).read_text())["rows"])
    for c in ("rank_amax", "rank_model", "truth_top1_modcos", "n_analog"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


GATES = {
    "no gate": lambda d: np.ones(len(d), bool),
    "cos>=0.50": lambda d: d.truth_top1_modcos >= .5,
    "cos>=0.65": lambda d: d.truth_top1_modcos >= .65,
    "cos>=0.80": lambda d: d.truth_top1_modcos >= .8,
    "anchors==5": lambda d: d.n_analog >= 5,
    "cos>=.65 & anchors>=5": lambda d: (d.truth_top1_modcos >= .65) & (d.n_analog >= 5),
}


def run_bench():
    print("=" * 96)
    print("E. ANALOG BENCH, gated rules: gate fires -> rank-1 rule, else shipped (2,4,6,8,10)")
    print("   mrr5 = mean contribution; delta vs shipped; paired bootstrap 95% CI")
    print("=" * 96)
    for scen in ("warm", "cold", "colder"):
        d = bench(scen)
        r = d.rank_amax.values
        base = np.array([contrib_new(x, SHIPPED) for x in r])
        print(f"\n-- {scen}  n={len(d)}  analogue top1={float((d.rank_amax == 1).mean()):.3f}  "
              f"shipped mrr5={base.mean():.5f}")
        for gname, g in GATES.items():
            m = g(d)
            for rname in ("rank1_12468", "rank1_13579", "slots3"):
                v = base.copy()
                pos = RULES[rname]
                v[m] = np.array([contrib_new(x, pos) for x in r[m]])
                dm, lo, hi = boot(v, base)
                print(f"   {gname:22s} fire={m.mean():.2f} {rname:12s} mrr5={v.mean():.5f} "
                      f"d={dm:+.5f} [{lo:+.5f},{hi:+.5f}]")
        # 2x2 with the bench's own weak base
        b1 = d.rank_model == 1
        a1 = d.rank_amax == 1
        print(f"   2x2 base_rank1={int(b1.sum())} analogue_top1={int(a1.sum())} both={int((a1 & b1).sum())}"
              f"  base1&ana_not1={int((b1 & ~a1).sum())}  ana1&base_not1={int((a1 & ~b1).sum())}")
        print(f"   P(base r1)={float(b1.mean()):.3f}  P(ana t1)={float(a1.mean()):.3f}  "
              f"P(ana t1 | base wrong)={float(a1[~b1].mean()) if (~b1).any() else float('nan'):.3f}  "
              f"P(ana t1 | base right)={float(a1[b1].mean()) if b1.any() else float('nan'):.3f}")


def run_sim():
    j = json.loads((W / "an_slots_score_warm.json").read_text())
    d = pd.DataFrame(j["rows"])
    for c in ("base_rank", "r_base", "r_shipped5", "r_slots3", "r_slots2", "r_slots1",
              "r_rank1_13579", "r_rank1_12468", "top1_cos", "n_agree", "gap", "top1_score",
              "truth_rank", "truth_rank_new", "n_new", "n_anchor"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.status == "ok"].copy()
    d["gap_frac"] = d.gap_frac if "gap_frac" in d else d.gap / d.top1_score.clip(lower=1e-9)
    print("\n" + "=" * 96)
    print("F. v66 SIM (real shipped 25-list), gated rules: gate fires -> rank-1 rule, else shipped")
    print("   the truth is a base member in almost every row, so a new candidate can rarely be the truth")
    print("=" * 96)

    def mrr(r):
        r = np.asarray(r, float)
        return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)

    base = mrr(d.r_shipped5.values)
    print(f"n={len(d)}  base top1={float((d.r_base == 1).mean()):.4f}  "
          f"shipped5 MRR={base.mean():.5f}  no-insert MRR={mrr(d.r_base.values).mean():.5f}")
    print("   is_truth and the frozen metric key agree on every row (position crosstab is diagonal): "
          f"{bool((d.r_base == d.base_rank).all())}")
    rows = []
    for rname in ("base", "slots1", "slots2", "slots3", "shipped5", "slots7",
                  "rank1_13579", "rank1_12468", "rank1_12345"):
        r = d["r_" + rname].values
        rows.append(dict(rule=rname, MRR=mrr(r).mean(),
                         fix1=int(((d.r_base != 1) & (r == 1)).sum()),
                         brk1=int(((d.r_base == 1) & (r != 1)).sum()),
                         lost25=int(((d.r_base.between(1, 25)) & (r == 0)).sum())))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    gates = {
        "no gate": np.ones(len(d), bool),
        "cos>=0.65": d.top1_cos >= .65,
        "cos>=0.80": d.top1_cos >= .8,
        "cos>=0.90": d.top1_cos >= .9,
        "n_agree>=3": d.n_agree >= 3,
        "gap_frac>=0.5": d.gap_frac >= .5,
        "cos>=.8 & gap>=.5": (d.top1_cos >= .8) & (d.gap_frac >= .5),
        "cos>=.9 & agree>=3": (d.top1_cos >= .9) & (d.n_agree >= 3),
    }
    for gname, m in gates.items():
        for rname in ("rank1_12468", "slots3", "slots2"):
            v = base.copy()
            v[m] = mrr(d.loc[m, "r_" + rname].values)
            dm, lo, hi = boot(v, base)
            print(f"   {gname:22s} fire={m.mean():.2f} n={int(m.sum()):3d} {rname:12s} "
                  f"MRR={v.mean():.5f} d={dm:+.5f} [{lo:+.5f},{hi:+.5f}]")
    # the decisive comparison: inside each slice, p_base vs q_tier_top1
    print("\n-- decisive: in each slice, P(base rank-1 correct) vs P(tier top-1 = truth)")
    bins = [("all", np.ones(len(d), bool)),
            ("cos>=0.65", d.top1_cos >= .65), ("cos>=0.80", d.top1_cos >= .8),
            ("cos>=0.90", d.top1_cos >= .9),
            ("agree>=3", d.n_agree >= 3), ("agree>=5", d.n_agree >= 5),
            ("gap_frac>=0.5", d.gap_frac >= .5)]
    out = []
    for name, m in bins:
        s = d[m]
        b1s = s.r_base == 1
        a1s = s.truth_rank == 1
        out.append(dict(slice=name, n=len(s),
                        p_base=float(b1s.mean()),
                        q_tier1=float(a1s.mean()),
                        q_tier5=float(s.truth_rank.between(1, 5).mean()),
                        both=float((b1s & a1s).mean())))
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # overlap 2x2
    b1 = d.r_base == 1
    a1 = d.truth_rank == 1
    print(f"\n   2x2 base_r1={int(b1.sum())} tier1={int(a1.sum())} both={int((a1 & b1).sum())} "
          f"base1_only={int((b1 & ~a1).sum())} tier1_only={int((a1 & ~b1).sum())} neither={int((~b1 & ~a1).sum())}")
    print(f"   disagreement slice: base right {int((b1 & ~a1).sum())}, tier right {int((a1 & ~b1).sum())}"
          f"  -> P(base right | disagree) = {float((b1 & ~a1).sum() / max((~a1 | b1).sum(), 1)):.3f}")
    for lab, m in [("base right", b1), ("base wrong", ~b1)]:
        s = d[m]
        print(f"   P(tier top1 | {lab}) = {float((s.truth_rank == 1).mean()):.3f}  n={len(s)}")
    for lab, m in [("tier1", a1), ("tier not1", ~a1)]:
        s = d[m]
        print(f"   P(base r1 | {lab}) = {float((s.r_base == 1).mean()):.3f}  n={len(s)}")
    # mass by base rank
    print("\n   base rank mass: r1={:.3f}  2-5={:.3f}  6-25={:.3f}  absent={:.3f}".format(
        float((d.r_base == 1).mean()), float(d.r_base.between(2, 5).mean()),
        float(d.r_base.between(6, 25).mean()), float((d.r_base == 0).mean())))
    return d


if __name__ == "__main__":
    run_bench()
    run_sim()
