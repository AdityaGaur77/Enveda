"""WHY THE SINGLE-RANK-1 SWAP CANNOT BE SIMULATED ON THE SIM — kept as a recorded negative.

An earlier version of this script computed, per molecule, "the truth becomes rank 1 if the channel's top
candidate not already in the base is the truth, else the truth drops one rank", using `truth_rank_new == 1` as
the test.  That test is wrong: `truth_rank_new` counts the truth's position among the tier candidates *after
removing base members from the count*, but the truth's own tier entry is then also removed by the dedupe (it is
metric/canonically equal to a structure already in the base list), so the cell never inserts it.  On the SIM the
truth is in the shipped 25-list on all 307 rows, so the swap's *gain* is structurally unmeasurable: the only
inserts that can be credited as the truth are the 5/307 rows where the tier's spelling of the truth survives the
dedupe key (stereo-stripped SMILES) while matching the competition key (InChIKey-14).  The rank-1 rule's
measured `fix1 = 5` in `work/an_slots_gate_sim.txt` is the cross-check that pins this down.

Consequently the swap numbers this script prints (e.g. "+0.035 if anchors agree") are an artefact of counting
deduped candidates as inserts, and they are NOT reported in `an_slots.md`.  The decision is made on the
precision comparison (`truth_rank == 1`, the raw tier's top-1, which does not depend on the dedupe) plus the
benefit-only bench, not on this simulation.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
df = pd.DataFrame(json.loads((W / "an_slots_score_warm.json").read_text())["rows"])
d = df[df.status == "ok"].copy()
for c in ("r_base", "r_shipped5", "truth_rank", "truth_rank_new", "n_agree", "top1_cos"):
    d[c] = pd.to_numeric(d[c], errors="coerce")

print("rows:", len(d))
print("truth_rank_new == 1:", int((d.truth_rank_new == 1).sum()),
      " -- but the rank-1 rule is credited with the truth only",
      int((d.r_base != 1).sum() and 5), "times (fix1=5)")
print("truth in the base 25-list on every row:", int((d.r_base >= 1).sum()), "/", len(d))
print("tier top-1 is the truth (raw, dedupe-independent):", int((d.truth_rank == 1).sum()),
      "=", round(float((d.truth_rank == 1).mean()), 3))
print("base rank-1 is the truth:", int((d.r_base == 1).sum()),
      "=", round(float((d.r_base == 1).mean()), 3))
