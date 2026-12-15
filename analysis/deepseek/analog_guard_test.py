"""Guard tests for the ANALOG cell: session guard and missing-asset fail-closed, no library work."""
import hashlib
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from analog_deployed import notebook_nnet

WORK = ROOT / "analysis/deepseek/work/analog_local"
CELL = ROOT / "analysis/deepseek/analog_cell.py"
sub = WORK / "submission.csv"
before = hashlib.sha256(sub.read_bytes()).hexdigest()

ns = notebook_nnet()
ns["_NNET_MIN_FREE_GB"] = 0.05
exec(compile(CELL.read_text(encoding="utf-8"), str(CELL), "exec"), ns)

# 1) session guard: NB_T0 nine hours ago
ns["NB_T0"] = time.time() - 9 * 3600
a = ns["_analog_overlay"](work=str(WORK), inp=str(ROOT), workers=1, nominal_s=600.0)
assert a["status"].startswith("skipped: session guard"), a["status"]
assert hashlib.sha256(sub.read_bytes()).hexdigest() == before

# 2) missing tier asset: empty input dir, same submission
ns["NB_T0"] = time.time()
empty = Path(tempfile.mkdtemp())
a = ns["_analog_overlay"](work=str(WORK), inp=str(empty), workers=1, nominal_s=600.0)
assert a["status"].startswith("no PubChem tier asset"), a["status"]
assert hashlib.sha256(sub.read_bytes()).hexdigest() == before

# 3) missing submission
a = ns["_analog_overlay"](work=str(empty), inp=str(empty), workers=1)
assert a["status"] == "no submission.csv", a["status"]

print("guard tests ok; submission sha unchanged", before[:16])
