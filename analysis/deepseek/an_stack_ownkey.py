"""AN-STACKAUDIT: size the own-key (insertion) contribution to the pick5 headline.

The an_full tier window is PubChem +/-10 ppm around the query's neutral mass; it does NOT
filter the query's own InChIKey-14, so when the truth is an exact tier row the insertion stage
can put the truth's own row back at an insertion slot. A row whose truth is absent from the
model's own 25-list can ONLY recover the truth that way: no other tier row carries that ik14.
So the own-key share of the headline is exactly the MRR earned on the rows with
rank_model == NaN, and it is an upper bound that no exclusion run can exceed.

Reports, per arm, the MRR split into (truth already in the model 25-list) vs (truth only
reachable by insertion), and the same split for the shipped amax-only cell, so the model
stage's own contribution is separated from "the tier contained the exact compound".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ARMS = ("rank_model", "shipped_cos4", "ins_full1", "ins_1_pool25")


def mrr(r):
    r = pd.to_numeric(r, errors="coerce").astype(float)
    return np.where((r >= 1) & (r <= 25), 1.0 / r, 0.0)


out = {}
for name in ("an_full_warm.json", "an_full_cold.json"):
    df = pd.DataFrame(json.loads((W / name).read_text(encoding="utf-8"))["rows"])
    rm = pd.to_numeric(df["rank_model"], errors="coerce")
    in_base = rm.notna()
    n = len(df)
    print("==", name, "rows", n, "truth in model 25-list", int(in_base.sum()))
    out[name] = dict(n=n, in_base=int(in_base.sum()), arms={})
    for arm in ARMS:
        v = mrr(df[arm])
        rec = dict(mrr25=float(v.mean()),
                   mrr_in_base=float(v[in_base].mean()) if in_base.any() else 0.0,
                   mrr_insert_only=float(v[~in_base].mean()) if (~in_base).any() else 0.0,
                   insert_only_rows=dict(n=int((~in_base).sum()),
                                         recovered=int((v[~in_base] > 0).sum())))
        out[name]["arms"][arm] = rec
        print(f"  {arm:13s} mrr25 {rec['mrr25']:.5f}  in-base {rec['mrr_in_base']:.5f}"
              f"  insertion-only {rec['mrr_insert_only']:.5f}"
              f"  ({rec['insert_only_rows']['recovered']}/{rec['insert_only_rows']['n']} rows)")
    # does the shipped amax-only cell already recover the same insertion-only rows?
    s = mrr(df["shipped_cos4"])
    for arm in ("ins_full1", "ins_1_pool25"):
        v = mrr(df[arm])
        iso = ~in_base
        both = int(((v > 0) & (s > 0) & iso).sum())
        only_arm = int(((v > 0) & (s == 0) & iso).sum())
        print(f"  {arm}: insertion-only rows recovered by shipped too {both},"
              f" by {arm} only {only_arm}")
        out[name]["arms"][arm]["vs_shipped_insert_only"] = dict(both=both, arm_only=only_arm, n=int(iso.sum()))
    # leak-free floor: what each arm keeps if the insertion-only rows are removed
    keep = in_base
    for arm in ARMS:
        out[name]["arms"][arm]["mrr25_excl_insert_only_rows"] = float(mrr(df[arm])[keep].mean())

print("\nleak-free floor over the warm in-base rows (what the cell would score on a tier that")
print("does not contain the exact compound):")
for arm in ARMS:
    print(f"  {arm:13s} warm {out['an_full_warm.json']['arms'][arm]['mrr25_excl_insert_only_rows']:.5f}"
          f"  cold {out['an_full_cold.json']['arms'][arm]['mrr25_excl_insert_only_rows']:.5f}")
(W / "an_stack_ownkey.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved", W / "an_stack_ownkey.json")
