"""AN-STACKAUDIT: exercise the real `an_pick5_cell._analog_score_one` path end to end.

The fail-closed harness stubs the scoring function at the overlay level, and the SIM bench copies
the same arithmetic into its own job(). This test drives the cell's own function with the real
PubChem tier arrays, the real notebook state, real spectra records and the real sanpier bundle, so
the 4-tuple return, the fused reorder and the records plumbing are covered by the shipped code.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
SANPIER = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

g = {"__name__": "an_pick5_real"}
src = (ROOT / "analysis/deepseek/an_pick5_cell.py").read_text(encoding="utf-8")
exec(compile(src, "an_pick5_cell.py", "exec"), g)

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

import analog_bench as ab
ab._init()
# the shipped pc arrays, through the bench's own loader
g["_AN_STATE"].update(
    mass=ab._W["mass"], off=ab._W["off"], buf=ab._W["buf"],
    Chem=Chem, gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))
g["_PICK5_ON"] = True
g["BUNDLE"] = str(SANPIER)

nb = pd.read_parquet(W / "an_slots_nb_warm.parquet").sort_values(["key", "prank"])
sp = pd.read_parquet(ROOT / "work/msgpt/sim0_test.parquet")
by = {}
for r in sp.itertuples(index=False):
    by.setdefault(str(r.molecule_id), []).append(dict(
        mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
        precursor_mz=float(r.precursor_mz), adduct=r.adduct,
        ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

hit = None
for key, grp in nb.groupby("key"):
    if str(key) in by:
        hit = (str(key), grp)
        break
key, grp = hit
anchors = [(float(r.modcos) ** 4, str(r.smiles)) for r in grp.itertuples(index=False)]
qprec, qad = float(grp.iloc[0].qprec), str(grp.iloc[0].qadduct)
neutral = qprec + (-1.00728 if qad.endswith("+") else 1.00728)

mid, cands, n_rows, fused = g["_analog_score_one"]((key, neutral, anchors, by[key]))
print("key", key, "rows", n_rows, "cands", len(cands), "fused_ok", fused,
      "model_loaded", g["_PICK5_W"].get("ok"), "err", g["_PICK5_W"].get("err"))
print("head", [(x[:40], s) for x, s in cands[:3]])

# the fused order must differ from pure amax when fusion is on
g["_PICK5_ON"] = False
_, cands_amax, _, _ = g["_analog_score_one"]((key, neutral, anchors, by[key]))
same = [x for _, x in cands] == [x for _, x in cands_amax]
print("fused order differs from amax order:", not same)
assert fused is True and len(cands) > 5 and not same
print("OK real path")
