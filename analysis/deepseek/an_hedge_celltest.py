"""Validate an_hedge_cell.py: compile, diff vs shipped cell, _hedge_swap == bench h2swap arm."""
import json, sys, py_compile, difflib
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
cell = ROOT / "analysis/deepseek/an_hedge_cell.py"
py_compile.compile(str(cell), doraise=True)
print("compiles OK")

# diff vs the shipped analog cell (last cell of the kz.analog notebook)
nb = json.load(open(ROOT / "analysis/deepseek/casmi26-p514-kz.analog.ipynb", encoding="utf-8"))
shipped = nb["cells"][-1]["source"]
if not isinstance(shipped, str):
    shipped = "".join(shipped)
mine = cell.read_text(encoding="utf-8")
diff = list(difflib.unified_diff(shipped.splitlines(), mine.splitlines(), lineterm="", n=1))
adds = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
dels = [l for l in diff if l.startswith("-") and not l.startswith("---")]
print("diff vs shipped: +%d -%d lines" % (len(adds), len(dels)))
print("--- removed lines ---")
for l in dels:
    print(l)
print("--- added lines (first 60) ---")
for l in adds[:60]:
    print(l)

# unit-test _hedge_swap against the eval's h2swap arm on all 307 dumped lists
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import an_hedge_eval as E
import an_hedge_cell as C

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
C._AN_STATE["Chem"] = Chem
C._AN_STATE["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

d = json.loads((E.W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r["status"] == "ok"]
pool = sorted({str(x) for r in rows for x in r["merged25"]})
F = E.fps(pool)
mismatch = 0
checked = 0
for r in rows:
    ids = [str(x) for x in r["ids25"]]
    tsmi = [str(x) for x in r["merged25"]]
    tans = {}
    for i in range(min(12, len(tsmi))):
        for j in range(i + 1, min(12, len(tsmi))):
            v = E.tan(F.get(tsmi[i]), F.get(tsmi[j]))
            if v is not None:
                tans[(i, j)] = v
    m = dict(key=str(r["key"]), ids=ids, kinds=r["kinds"], tans=tans,
             truth_id=r.get("truth_id"), truth=int(r["truth_rank"]), n_new=int(r["n_new"]),
             half="fit", tan12=tans.get((0, 1)))
    arm_order = E.apply_arm(m, "h2swap", 0.55, 0.5)
    arm_list = [tsmi[i] for i in arm_order] if arm_order is not None else tsmi
    cell_list = C._hedge_swap(tsmi)
    checked += 1
    if cell_list != arm_list:
        mismatch += 1
        if mismatch <= 3:
            print("MISMATCH", r["key"])
print("checked", checked, "mismatches", mismatch)
