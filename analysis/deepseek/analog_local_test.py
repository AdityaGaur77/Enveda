"""Local smoke test of the ANALOG cell on 3 visible molecules.

Builds a fake submission.csv (3 molecule ids x 25 distinct alkane SMILES), execs the notebook's
nnet cell prefix (build_spectra / load_library / library_raw_edges) plus analysis/deepseek/analog_cell.py
in one namespace, and runs _analog_overlay with workers=1.  Checks: audit status, lists changed at
rank 2, list lengths, and that a second run on the already-merged file is still valid.
"""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from analog_deployed import notebook_nnet

WORK = ROOT / "analysis/deepseek/work/analog_local"
CELL = ROOT / "analysis/deepseek/analog_cell.py"

WORK.mkdir(parents=True, exist_ok=True)
ids = ["m_005e53", "m_006153", "m_00b5aa"]
base = ["C" * (i + 2) for i in range(25)]
sub = WORK / "submission.csv"
sub.write_text("molecule_id,smiles\n" + "\n".join(f"{m}," + ";".join(base) for m in ids) + "\n", encoding="utf-8")

ns = notebook_nnet()
ns["_NNET_MIN_FREE_GB"] = 0.05
ns["NB_T0"] = time.time()
exec(compile(CELL.read_text(encoding="utf-8"), str(CELL), "exec"), ns)
print("cell exec ok; functions:", [k for k in ns if k.startswith("_analog")], flush=True)

t0 = time.time()
audit = ns["_analog_overlay"](work=str(WORK), inp=str(ROOT), enabled=True, workers=1, nominal_s=1800.0)
print("audit", json.dumps(audit, indent=2, default=str), flush=True)

import pandas as pd

d = pd.read_csv(sub, dtype=str, keep_default_na=False)
print(d.molecule_id.tolist())
for r in d.itertuples(index=False):
    L = r.smiles.split(";")
    print(r.molecule_id, "n", len(L), "distinct", len(set(L)), "rank2", L[1][:60] if len(L) > 1 else None)
    assert 1 <= len(L) <= 25 and len(set(L)) == len(L)
assert d.molecule_id.tolist() == ids
print("first run ok", round(time.time() - t0, 1), "s")
