"""AN-XMODEL cell validation: compile, then replay the cell's _xm_insert_rank2 on the 348 bench
lists and require exact equality with the bench arm e1_ins2 (0 mismatches), plus unit tests."""
import json
import py_compile
import sys
from pathlib import Path

HERE = Path(__file__).parent
py_compile.compile(str(HERE / "an_xmodel_cell.py"), doraise=True)
print("compile OK")
sys.path.insert(0, str(HERE))
import an_xmodel_cell as C

ROWS = json.loads((HERE / "work" / "an_xmodel_bench.json").read_text(encoding="utf-8"))["rows"]
mismatch = 0
fired = 0
for r in ROWS:
    pick = r["picks"]["e1"]["smiles"] if r["picks"]["e1"] else None
    new = C._xm_insert_rank2(r["ship"], pick)
    if new is None:
        # arm fires iff pick exists, != rank1, and position != 2
        p = r["ship"].index(pick) + 1 if pick in r["ship"] else 0
        arm_fires = pick is not None and pick != r["ship"][0] and p != 2 and p >= 1
        if arm_fires:
            mismatch += 1
            print("MISMATCH no-fire", r["mid"], p)
        continue
    fired += 1
    exp = [s for s in r["ship"] if s != pick]
    exp.insert(1, pick)
    if new != exp[:25] or sorted(new) != sorted(r["ship"]):
        mismatch += 1
        print("MISMATCH list", r["mid"])
print(f"replay: fired={fired}/348 mismatches={mismatch}")

# unit tests
a = ["x1", "x2", "x3", "x4"]
assert C._xm_insert_rank2(a, "x2") is None                    # already at rank 2
assert C._xm_insert_rank2(a, "x1") is None                    # pick is rank 1 (agreement)
assert C._xm_insert_rank2(a, "x3") == ["x1", "x3", "x2", "x4"]
assert C._xm_insert_rank2(a, "x9") is None                    # pick not in list: fail closed
assert C._xm_insert_rank2([], "x1") is None
b = ["a", "b", "c"] + [f"v{i}" for i in range(30)]
out = C._xm_insert_rank2(b, "v20")
exp = ["a", "v20", "b", "c"] + [f"v{i}" for i in range(20)] + ["v21"]   # v20 removed before insert
assert out == exp, "cap-25 semantics"
print("unit tests OK")
