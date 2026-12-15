"""AN-SLOTS phase 1: slot arithmetic on (a) the analogue bench (tier regime, warm/cold/colder)
and (b) the v66 SIM real final lists (strong-base regime, exact displacement).

No retrieval is run here: the analogue bench already has the truth's pure-analogue tier rank
(`rank_amax`) under the deployed choices, and on the SIM the inserted candidates can never be the
truth (it is already in the base list, and the cell dedupes by canonical SMILES), so the merge's
effect there is pure displacement and can be computed exactly from `final_rank`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
Q = 796 / 897
BASE_MRR = 0.0135  # analog.md: rank_model under the 1/(2r) merge convention


def load(name):
    j = json.loads((W / name).read_text())
    df = pd.DataFrame(j["rows"])
    df["rank_amax"] = pd.to_numeric(df["rank_amax"], errors="coerce")
    df["rank_model"] = pd.to_numeric(df["rank_model"], errors="coerce")
    return df


def slot_mrr(r, positions):
    """r = truth's rank among new candidates (1..); contribution 1/output_rank if r <= len(positions)."""
    r = np.asarray(r, dtype=float)
    out = np.zeros(len(r))
    for j, p in enumerate(positions):
        out[np.isfinite(r) & (r == j + 1)] = 1.0 / p
    return out


def merge_rank(base_rank, n_new, positions):
    """Final rank of a base-list element at 1-based base_rank after n_new inserts at output `positions`.
    positions are 1-based output slots; the merge places new[j] there and shifts base right; dedupe/truncate 25.
    Returns 0 when the element falls past rank 25."""
    seq = []  # 1 = new, 0 = base
    bi, ni = 0, 0
    pset = set(positions[:n_new])
    rank = 1
    maxlen = 25 + n_new
    while rank <= maxlen:
        if rank in pset:
            seq.append(1)
            ni += 1
        else:
            seq.append(0)
        rank += 1
        if ni >= n_new and len(seq) >= 25 + n_new:
            break
    seen, out = 0, []
    for kind in seq:
        if kind == 1:
            out.append(("new", -1))
            continue
        out.append(("base", bi))
        bi += 1
    # position of the base element base_rank-1
    for i, (kind, idx) in enumerate(out):
        if kind == "base" and idx == base_rank - 1:
            return i + 1 if i + 1 <= 25 else 0
    return 0


def sim_base():
    frames = []
    for k in range(6):
        d = pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
        d["shard"] = k
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    t = df[df.is_truth == 1].copy()
    # one truth per molecule; final_rank is its position in the shipped 25-list
    t = t.drop_duplicates("mid")
    return t


def boot_pairs(a, b, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    d = (a[idx] - b[idx]).mean(1)
    return dict(mean=float(a.mean() - b.mean()),
                lo95=float(np.quantile(d, 0.025)), hi95=float(np.quantile(d, 0.975)),
                p_le0=float((d <= 0).mean()))


RULES = {
    "none(0)": (),
    "1_slot_2": (2,),
    "2_slots_2_4": (2, 4),
    "3_slots_2_4_6": (2, 4, 6),
    "4_slots_2_4_6_8": (2, 4, 6, 8),
    "5_shipped_2_4_6_8_10": (2, 4, 6, 8, 10),
    "6_slots_+12": (2, 4, 6, 8, 10, 12),
    "7_slots_+12_14": (2, 4, 6, 8, 10, 12, 14),
    "rank1_1_3_5_7_9": (1, 3, 5, 7, 9),
    "rank1_1_2_4_6_8": (1, 2, 4, 6, 8),
    "rank1_1_2_3_4_5": (1, 2, 3, 4, 5),
    "rank1_then_5": (1, 2, 4, 6, 8, 10),
}


def phase_analog():
    print("\n" + "=" * 100)
    print("A. ANALOG BENCH (100 held-out, deployed choices): truth's pure-analogue tier rank -> output slot")
    print("   contribution = 1/position; arm mrr5 = mean; headline gain = 0.4*(796/897)*mrr5")
    print("=" * 100)
    data = {
        "warm": load("analog_deployed_w4.json"),
        "cold": load("an_cold_enveda.json"),
        "colder": load("an_cold2.json"),
    }
    rows = []
    for scen, df in data.items():
        r = df.rank_amax.values
        for name, pos in RULES.items():
            v = slot_mrr(r, pos)
            rows.append(dict(scen=scen, rule=name, n_slots=len(pos), mrr5=v.mean(),
                             gain=0.4 * Q * v.mean(),
                             top1=float(np.mean(v > 0.99)) if pos and pos[0] == 1 else 0.0,
                             hit=float(np.mean(v > 0)),
                             per=v))
    tab = pd.DataFrame(rows)
    for scen in data:
        sub = tab[tab.scen == scen]
        print(f"\n-- {scen}")
        print(sub[["rule", "n_slots", "mrr5", "gain", "hit"]].to_string(index=False,
              float_format=lambda x: f"{x:.5f}"))
        base = sub[sub.rule == "5_shipped_2_4_6_8_10"].per.iloc[0]
        for name in ("rank1_1_3_5_7_9", "rank1_1_2_4_6_8", "rank1_1_2_3_4_5"):
            v = sub[sub.rule == name].per.iloc[0]
            b = boot_pairs(v, base)
            print(f"   {name:22s} vs shipped5 Δmrr={v.mean()-base.mean():+.5f} "
                  f"[{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}")
        for name in ("1_slot_2", "2_slots_2_4", "3_slots_2_4_6", "4_slots_2_4_6_8",
                     "6_slots_+12", "7_slots_+12_14"):
            v = sub[sub.rule == name].per.iloc[0]
            b = boot_pairs(v, base)
            print(f"   {name:22s} vs shipped5 Δmrr={v.mean()-base.mean():+.5f} "
                  f"[{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}")
    return data, tab


def phase_conf(data):
    print("\n" + "=" * 100)
    print("B. CONFIDENCE: can top-1 neighbour cosine / anchor count lift analogue top-1 precision?")
    print("=" * 100)
    for scen, df in data.items():
        print(f"\n-- {scen}  (n={len(df)}, analogue rank1={int((df.rank_amax == 1).sum())})")
        d = df.copy()
        bins = [(-0.01, 0.0), (0.0, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 0.9), (0.9, 1.01)]
        out = []
        for lo, hi in bins:
            m = (d.truth_top1_modcos > lo) & (d.truth_top1_modcos <= hi)
            if m.sum():
                out.append(dict(cos=f"({lo:.2f},{hi:.2f}]", n=int(m.sum()),
                                rank1=float((d.loc[m, "rank_amax"] == 1).mean()),
                                top5=float((d.loc[m, "rank_amax"] <= 5).mean())))
        print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        out = []
        for lo, hi, lab in [(0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 5, "5")]:
            m = d.n_analog.between(lo, hi)
            if m.sum():
                out.append(dict(anchors=lab, n=int(m.sum()),
                                rank1=float((d.loc[m, "rank_amax"] == 1).mean()),
                                top5=float((d.loc[m, "rank_amax"] <= 5).mean())))
        print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # combined high-confidence tail
    print("\ncombined tails (warm):")
    d = data["warm"]
    for cs in (0.5, 0.65, 0.8, 0.9):
        for na in (1, 2, 5):
            m = (d.truth_top1_modcos >= cs) & (d.n_analog >= na)
            if m.sum():
                print(f"  cos>={cs:.2f} & anchors>={na}: n={int(m.sum()):3d} "
                      f"rank1={float((d.loc[m,'rank_amax']==1).mean()):.3f} "
                      f"top5={float((d.loc[m,'rank_amax']<=5).mean()):.3f}")


def phase_sim(t):
    print("\n" + "=" * 100)
    print("C. v66 SIM (real shipped final-25 list): exact displacement cost of each slot rule")
    print("=" * 100)
    print("molecules", len(t), "base top1", float((t.final_rank == 1).mean()),
          "base MRR@25", float(np.mean(np.where(t.final_rank <= 25, 1 / t.final_rank, 0))),
          "truth in 25", int((t.final_rank <= 25).sum()))
    print("base rank histogram 1..10", {int(k): int(v) for k, v in
          t.final_rank.value_counts().sort_index().head(10).items()})
    b0 = np.where(t.final_rank <= 25, 1 / t.final_rank, 0.0).astype(float)
    rows = []
    for name, pos in RULES.items():
        n = len(pos)
        if n == 0:
            v = b0
        else:
            v = np.array([1.0 / merge_rank(int(b), n, pos) if merge_rank(int(b), n, pos) else 0.0
                          for b in t.final_rank])
        rows.append(dict(rule=name, n_slots=n, mrr=float(v.mean()),
                         d_vs_base=float(v.mean() - b0.mean()),
                         top1=float(np.mean(v > 0.99)),
                         lost25=int(np.sum((b0 > 0) & (v == 0))),
                         per=v))
    tab = pd.DataFrame(rows)
    print(tab[["rule", "n_slots", "mrr", "top1", "lost25"]].to_string(
        index=False, float_format=lambda x: f"{x:.5f}"))
    base = tab[tab.rule == "5_shipped_2_4_6_8_10"].per.iloc[0]
    for name in ("3_slots_2_4_6", "2_slots_2_4", "rank1_1_3_5_7_9", "rank1_1_2_4_6_8"):
        v = tab[tab.rule == name].per.iloc[0]
        b = boot_pairs(v, base)
        print(f"   {name:22s} vs shipped5 Δmrr={v.mean()-base.mean():+.5f} "
              f"[{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}")
    return tab


def phase_board(data):
    print("\n" + "=" * 100)
    print("D. BOARD ARITHMETIC for 'allow rank 1' (from strongbase.md §4: rank1 0.440, mass 2-25 0.041, absent 0.388)")
    print("=" * 100)
    p1, pa = 0.440, 0.388
    for scen, df in data.items():
        r1 = float((df.rank_amax == 1).mean())
        max_benefit = pa * 0.5          # every absent truth is the analogue top-1 (theoretical maximum)
        cost = p1 * 0.5                 # every rank-1 truth is demoted to 2
        print(f"{scen:7s}: analogue top-1 rate {r1:.3f} (<= {pa:.3f} absent)  "
              f"max benefit {max_benefit:+.3f}  cost {cost:+.3f}  net {max_benefit-cost:+.3f}"
              f"   break-even needs top1 > {p1:.3f}")


if __name__ == "__main__":
    data, tab = phase_analog()
    phase_conf(data)
    t = sim_base()
    phase_sim(t)
    phase_board(data)
