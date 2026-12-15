"""Arithmetic for absent.md: cap-raise projection and the board bar."""
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
cut = b[~b.truth_in_cap].copy()

ABSENT = 0.388          # budget.md, hidden bucket share
TIE = 0.008             # LB tie band / board deltas below this are ties

print("absent bucket ceiling if every absent truth becomes rank 1: +%.3f" % ABSENT)
print("bar +%.3f  ->  needs %.2f %% of all molecules recovered at rank 1 = %.2f %% of the bucket"
      % (TIE, 100 * TIE / ABSENT, 100 * TIE / ABSENT / ABSENT))
print("bar +0.015 -> needs %.2f %% of all molecules = %.2f %% of the bucket"
      % (100 * 0.015 / ABSENT, 100 * 0.015 / ABSENT / ABSENT))
print()

# --- R1: cap raise, exchangeable-competitor projection ------------------------------------
# The truth's frag_def rank r60 is measured against the 60 engine-chosen rivals only.
# If the extra candidates a bigger cap admits are exchangeable with those rivals, the
# truth's expected rank at cap c is 1 + (r60-1)*c/60.
print("R1 cap raise, projected with exchangeable extra candidates (truth rank / cap / P(top25))")
for c in (60, 100, 200, 500):
    r = 1 + (cut.frag_def.astype(float) - 1) * c / 60.0
    p25 = float((r <= 25).mean())
    p100 = float((r <= 100).mean())
    print(f"  cap {c:>4}: median projected rank {np.median(r):.0f}  P(top25) {p25:.3f}  P(top100) {p100:.3f}"
          f"  -> molecules rescued {p25:.3f} x {len(cut)/len(b):.4f} = {p25*len(cut)/len(b):.4f}")
print()

# --- R3: big_depth through the frozen slot budget ------------------------------------------
M25 = 0.0302           # rank_model MRR@25 on the tier
print("R3 big_depth: tier MRR@25 %.4f; absolute if all 25 slots are tier-owned: %.4f"
      % (M25, ABSENT * M25))
print("   frozen 5-slot channel measured +0.0048 = %.2f %% of the bucket" % (100 * 0.0048 / ABSENT))
print("   to clear +%.3f the tier scorer needs MRR@25 >= %.4f (x all 25 slots)"
      % (TIE, TIE / ABSENT))
print("   to clear +0.015: MRR@25 >= %.4f" % (0.015 / ABSENT))
print()

# --- R2 ------------------------------------------------------------------------------------
print("R2 formula/adduct re-vote: 0.000 MRR gain, fires on 4/1960 = 0.20 % of molecules")
print()

# --- coverage of the bucket by each rescue --------------------------------------------------
print("best measured rescue as a share of the bucket: %.2f %%" % (100 * 0.0048 / ABSENT))
print("remaining gap to the tie band: %.4f absolute = %.2f %% of all molecules"
      % (TIE - 0.0048, 100 * (TIE - 0.0048)))
