"""AN_NEG: analogue voting gain on negative-only molecules vs positive/dual.

The antialgorithm default here would be "run the same analogue voting and report it works." The
project-specific move: negative-only molecules have NO [M+H]+ spectrum, so ICE/GL cannot score them
and the tier falls back to popularity. The analogue channel's [M-H]- library spectra DO cover them.
So the incumbent is weaker, the analogue vote is the ONLY structural signal, and more slots might pay
because the alternative (popularity) is worse than for positive-mode molecules.

Uses the big_depth bench (100 class-3 timsTOF truths) split by mode availability. Reuses the
analogue scores from analog_deployed_w4.json (already computed for all 100).

Run: py -3.14 -X utf8 analysis/deepseek/an_neg_run.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
OUT = ROOT / "analysis/deepseek/out_class3"
SLOTS_STD = np.array([2, 4, 6, 8, 10], float)
SLOTS_DENSE = np.array([2, 3, 4, 5, 6], float)
SLOTS_WIDE = np.array([2, 3, 5, 8, 13], float)
SLOTS_ALL = {"std": SLOTS_STD, "dense": SLOTS_DENSE, "wide": SLOTS_WIDE, "ten": np.arange(2, 12, 1.0)}
SCF = 0.4 * 0.887


def main():
    # ---- load the analog bench (100 molecules with analogue ranks)
    ab = json.loads((WORK / "analog_bench.json").read_text())
    rows = ab["rows"]
    bd = json.loads((WORK / "big_depth_bench.json").read_text())
    bd_rows = {r["key"]: r for r in bd["rows"]}

    # ---- load the spectra to determine mode availability
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp["inchikey14"] = sp.inchikey14.astype(str)
    mode_of = {}
    for ik, g in sp.groupby("inchikey14"):
        ads = set(g.adduct)
        has_pos = "[M+H]+" in ads
        has_neg = "[M-H]-" in ads
        if has_pos and has_neg:
            mode_of[ik] = "dual"
        elif has_pos:
            mode_of[ik] = "pos_only"
        elif has_neg:
            mode_of[ik] = "neg_only"
        else:
            mode_of[ik] = "other"
    print("mode distribution:", {k: sum(1 for v in mode_of.values() if v == k) for k in
          ("dual", "pos_only", "neg_only", "other")})

    # ---- split the 100 bench molecules by mode
    groups = {"dual": [], "pos_only": [], "neg_only": []}
    for r in rows:
        k = r["key"]
        mode = mode_of.get(k, "other")
        if mode in groups:
            groups[mode].append(r)

    for tag, items in groups.items():
        print(f"  {tag}: {len(items)} molecules")

    # ---- metrics for each group × each slot config × each ranking arm
    def merge5(rank_val, slots):
        if rank_val is None or rank_val > len(slots):
            return 0.0
        return 1.0 / slots[int(rank_val) - 1]

    def mrr25(rank_val):
        if rank_val is None or rank_val > 25:
            return 0.0
        return 1.0 / rank_val

    ARMS = [
        ("popularity", "rank_pop"),
        ("spectrum model", "rank_model"),
        ("blend (deployed)", "rank_blend"),
        ("analogue (deployed cos^4)", "rank_amax"),
        ("analogue fused model z 0.75", "rank_m1_amax"),
    ]

    print(f"\n{'group':12s} {'arm':28s} {'n':>4s} {'medrank':>8s} {'top5':>5s} {'top25':>6s} "
          f"{'MRR@25':>8s} | slot configs (5-slot merge, board MRR)")
    print("-" * 130)

    all_results = {}
    for tag in ("dual", "pos_only", "neg_only"):
        items = groups[tag]
        if not items:
            continue
        for arm_name, rank_key in ARMS:
            ranks = [r.get(rank_key) for r in items]
            vals = [x if x is not None else 10 ** 6 for x in ranks]
            med = float(np.median(vals))
            t5 = sum(1 for x in vals if x <= 5)
            t25 = sum(1 for x in vals if x <= 25)
            mrr = float(np.mean([mrr25(v) for v in vals]))

            # 5-slot merge for each slot config
            merges = {}
            for sc_name, slots in SLOTS_ALL.items():
                gains = [merge5(v, slots) for v in vals]
                mg = float(np.mean(gains)) * SCF
                merges[sc_name] = round(mg, 4)

            label = f"{tag:12s} {arm_name:28s} {len(items):4d} {med:8.0f} {t5:5d} {t25:6d} {mrr:8.4f}"
            slot_str = " | ".join(f"{k}: {v:+.4f}" for k, v in merges.items())
            print(f"{label} | {slot_str}")
            all_results[f"{tag}/{arm_name}"] = dict(
                n=len(items), median_rank=med, top5=t5, top25=t25, mrr25=mrr, merges=merges)

        print()

    # ---- the key question: negative-only molecules, analogue voting, dense vs standard slots
    neg = groups["neg_only"]
    if neg:
        print("=" * 70)
        print("NEGATIVE-ONLY: analogue voting with different slot configs")
        print("=" * 70)
        for arm_name, rank_key in ARMS:
            vals = [r.get(rank_key) for r in neg]
            vals = [x if x is not None else 10 ** 6 for x in vals]
            for sc_name, slots in SLOTS_ALL.items():
                gains = [merge5(v, slots) for v in vals]
                mg = float(np.mean(gains)) * SCF
                print(f"  {arm_name:28s} slots {sc_name:6s}: {mg:+.4f}")

        # bootstrap CI for the best config
        best_arm = "analogue (deployed cos^4)"
        vals = [r.get("rank_amax") for r in neg]
        vals = [x if x is not None else 10 ** 6 for x in vals]
        rng = np.random.default_rng(23)
        for sc_name, slots in SLOTS_ALL.items():
            gains = np.array([merge5(v, slots) for v in vals]) * SCF
            idx = rng.integers(0, len(gains), size=(20000, len(gains)))
            bs = gains[idx].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {best_arm:28s} slots {sc_name:6s}: {gains.mean():+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]")

    # ---- warm vs cold (from an_cold.md convention)
    # warm = the truth's structure is in the analogue's neighbour list (identity-adjacent)
    # cold = the truth's structure is NOT in the neighbour list (genuine analogue voting)
    # from analog.md §3: the neighbour Tanimoto to the truth splits the gain
    print("\n warm/cold split for negative-only (by nearest-analogue Tanimoto):")
    for r in neg:
        tmax = r.get("truth_tmax", 0)
        r["_warm"] = tmax >= 0.30
    warm = [r for r in neg if r["_warm"]]
    cold = [r for r in neg if not r["_warm"]]
    print(f"  warm (Tanimoto >= 0.30): {len(warm)}, cold: {len(cold)}")
    for sc_name, slots in SLOTS_ALL.items():
        gw = np.array([merge5(r.get("rank_amax") or 10 ** 6, slots) for r in warm]) * SCF if warm else np.array([0.0])
        gc = np.array([merge5(r.get("rank_amax") or 10 ** 6, slots) for r in cold]) * SCF if cold else np.array([0.0])
        print(f"  slots {sc_name:6s}: warm {gw.mean():+.4f} (n={len(warm)})  cold {gc.mean():+.4f} (n={len(cold)})")

    json.dump(dict(mode_counts={k: sum(1 for v in mode_of.values() if v == k) for k in
                ("dual", "pos_only", "neg_only", "other")},
                results=all_results),
              open(OUT / "an_neg_run.json", "w"), indent=1)
    print(f"\nwrote {OUT}/an_neg_run.json")


if __name__ == "__main__":
    main()
