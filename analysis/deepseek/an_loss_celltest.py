"""Smoke-test the an_loss_gate cell functions with an injected floor table."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
src = (ROOT / "analysis/deepseek/an_loss_gate.py").read_text(encoding="utf-8")
compile(src, "an_loss_gate.py", "exec")
print("cell compiles OK")

import sys
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from an_loss_trainfit import LOSSES

table = {n: (m, 0.05, sm) for n, m, sm in LOSSES}
g = {"__name__": "an_loss_gate_test"}
src2 = src.replace("{  # loss name -> (monoisotopic mass, rel-intensity floor, [SMARTS])\n    'AN_LOSS_FLOOR_TABLE_PLACEHOLDER',\n}",
                   repr(table))
assert "PLACEHOLDER" not in src2
exec(compile(src2, "an_loss_gate.py", "exec"), g)

# demotion logic
dem = g["_anloss_demote_list"]
smarts = {"oh": "[OX2H1]", "cooh": "[CX3](=O)[OX2H1]"}
g2 = dict(g)
lst = ["CC(=O)O", "CCCC", "OC(=O)CCC", "CCCCCCO"]
# oh fires (floor 0 -> mrl 1.0): candidates without OH demoted; rank 1 protected
mrl = {"oh": 1.0, "cooh": 0.0}
tab2 = {"oh": (18.010565, 0.5, ["[OX2H1]"]), "cooh": (43.989829, 0.9, ["[CX3](=O)[OX2H1]"])}
from rdkit import Chem as _Ch
chem = {"[OX2H1]": _Ch.MolFromSmarts("[OX2H1]"), "[CX3](=O)[OX2H1]": _Ch.MolFromSmarts("[CX3](=O)[OX2H1]")}
g["_AN_LOSS_FLOORS"] = tab2
new, fired = g["_anloss_demote_list"](lst, mrl, chem)
print("demote result", new, fired)
assert new[0] == lst[0]                       # rank 1 untouched
assert new[-1] == "CCCC"                      # the OH-less candidate demoted to the bottom
assert set(new) == set(lst) and len(new) == len(lst)
# nothing fired -> unchanged
new2, fired2 = g["_anloss_demote_list"](lst, {"oh": 0.1, "cooh": 0.0}, chem)
assert new2 == lst and fired2 == []
print("demotion logic OK")

# detection on a real bench molecule
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
mass = dict(zip(pop.key.astype(str), pop.mass))
sp["inchikey14"] = sp.inchikey14.astype(str)
gdf = sp[sp.inchikey14 == "CFGDJSMZFLBJHG"]
rows = g["_anloss_neutral_masses"](gdf.rename(columns={"inchikey14": "molecule_id"}))
print("usable spectra rows:", len(rows), "of", len(gdf))
mrl = g["_anloss_detect"](rows)
print("mrl:", {k: round(v, 3) for k, v in mrl.items() if v > 0})
print("cell smoke test OK")
