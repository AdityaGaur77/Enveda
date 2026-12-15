"""AN-TIME: end-to-end run of the shipped analog overlay at hidden scale (400 visible molecules).

Runs the notebook's own `_analog_overlay` once on a synthetic submission.csv covering all 400 test
molecules, then exercises the three failure paths on copies of that file:
  1. session guard (NB_T0 far in the past)  -> skipped, bytes identical
  2. TimeoutError inside the library stage  -> 'failed closed', bytes identical
  3. no candidates (budget expired in scoring) -> 'applied, no list changed', bytes identical

Windows has no fork, so the overlay's own worker branch falls back to serial scoring here; the hidden
run (Linux) uses 4 forked workers. Serial per-task cost is taken from an_time_parts.py and divided by 4.

Run: py -3.14 -X utf8 analysis/deepseek/an_time_full.py
"""
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work/an_time_full"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"


def nb_cell(marker, nth=0):
    nb = json.loads(NB.read_text(encoding="utf-8"))
    hits = [c for c in nb["cells"] if "code" == c["cell_type"] and marker in "".join(c["source"])]
    return "".join(hits[nth]["source"])


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    inp = WORK / "input"
    inp.mkdir(exist_ok=True)
    for name, target in (("train.parquet", ROOT / "data/train.parquet"),
                         ("test.parquet", ROOT / "data/test.parquet"),
                         ("pc_mass.npy", PC / "pc_mass.npy"),
                         ("pc_off.npy", PC / "pc_off.npy"),
                         ("pc_smiles.npy", PC / "pc_smiles.npy")):
        link = inp / name
        if not link.exists():
            try:
                os.link(target, link)
            except OSError:
                shutil.copy2(target, link)

    ns = {"__name__": "an_time_full", "NB_T0": time.time()}
    exec(compile(nb_cell("_NNET_NOTEBOOK = True"), "<nnet>", "exec"), ns)
    exec(compile(nb_cell("# ===== ANALOG: library-analogue voting"), "<analog>", "exec"), ns)
    ns["_NNET_MIN_FREE_GB"] = 0.5

    test = pd.read_parquet(ROOT / "data/test.parquet", columns=["molecule_id"])
    ids = list(dict.fromkeys(test.molecule_id.astype(str)))
    first = pq.ParquetFile(ROOT / "data/train.parquet").read_row_group(0, columns=["normalized_smiles"])
    cand = [s for s in first.column("normalized_smiles").to_pylist() if s and 8 < len(s) < 140][:25]
    assert len(cand) == 25, len(cand)

    work = WORK / "work_applied"
    work.mkdir(exist_ok=True)
    sub = pd.DataFrame({"molecule_id": ids, "smiles": [";".join(cand)] * len(ids)})
    sub.to_csv(work / "submission.csv", index=False)
    before = (work / "submission.csv").read_bytes()

    t = time.perf_counter()
    audit = ns["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=4)
    wall = time.perf_counter() - t
    after = (work / "submission.csv").read_bytes()
    applied = dict(audit=audit, wall_s=round(wall, 1), bytes_changed=after != before,
                   rows_after=len(pd.read_csv(work / "submission.csv", dtype=str)),
                   order_ok=list(pd.read_csv(work / "submission.csv", dtype=str).molecule_id) == ids)
    print("APPLIED", json.dumps({k: v for k, v in applied.items() if k != "audit"}), flush=True)

    # 1) session guard
    work1 = WORK / "work_guard"
    work1.mkdir(exist_ok=True)
    shutil.copy2(work / "submission.csv", work1 / "submission.csv")
    b1 = (work1 / "submission.csv").read_bytes()
    ns["NB_T0"] = time.time() - 9.0 * 3600
    a1 = ns["_analog_overlay"](work=str(work1), inp=str(inp), enabled=True, workers=1)
    ns["NB_T0"] = time.time()
    guard = dict(status=a1["status"], identical=(work1 / "submission.csv").read_bytes() == b1)

    # 2) exception inside the library stage -> failed closed
    work2 = WORK / "work_timeout"
    work2.mkdir(exist_ok=True)
    shutil.copy2(work / "submission.csv", work2 / "submission.csv")
    b2 = (work2 / "submission.csv").read_bytes()
    real_load = ns["load_library"]

    def bang(*a, **k):
        raise TimeoutError("NNET time budget exhausted")

    ns["load_library"] = bang
    a2 = ns["_analog_overlay"](work=str(work2), inp=str(inp), enabled=True, workers=1)
    ns["load_library"] = real_load
    timeout = dict(status=a2["status"], identical=(work2 / "submission.csv").read_bytes() == b2)

    # 3) budget expired during scoring -> no candidates -> no list changed
    work3 = WORK / "work_nocand"
    work3.mkdir(exist_ok=True)
    shutil.copy2(work / "submission.csv", work3 / "submission.csv")
    b3 = (work3 / "submission.csv").read_bytes()
    real_score = ns["_analog_score_one"]
    ns["_analog_score_one"] = lambda task: (task[0], [], 0)
    a3 = ns["_analog_overlay"](work=str(work3), inp=str(inp), enabled=True, workers=1)
    ns["_analog_score_one"] = real_score
    nocand = dict(status=a3["status"], identical=(work3 / "submission.csv").read_bytes() == b3)

    out = dict(applied=applied, guard=guard, timeout=timeout, nocand=nocand)
    (WORK / "an_time_full.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("RESULT", json.dumps({k: v for k, v in out.items() if k != "applied"}, default=str), flush=True)


if __name__ == "__main__":
    main()
