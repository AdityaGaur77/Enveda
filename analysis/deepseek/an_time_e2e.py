"""AN-TIME: end-to-end analog overlay on 100 visible molecules (the authoritative wall clock).

The shipped cell with the shipped parameters, on a synthetic submission.csv of 100 test molecules
and 25 real candidate SMILES each. Windows has no fork, so the score stage runs serially here; the
hidden rerun on Kaggle uses 4 forked workers. The audit's elapsed_s is the number to scale.

Run: py -3.14 -X utf8 analysis/deepseek/an_time_e2e.py
"""
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work/an_time_e2e"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"


def nb_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    nnet = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    analog = next("".join(c["source"]) for c in nb["cells"] if "_ANALOG_NOTEBOOK = True" in "".join(c["source"]))
    return nnet.split("\ndef run(")[0], analog


def link(src, dst):
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def main(n=100):
    WORK.mkdir(parents=True, exist_ok=True)
    inp = WORK / "input"
    inp.mkdir(exist_ok=True)
    for name in ("train.parquet", "test.parquet"):
        link(ROOT / "data" / name, inp / name)
    for name in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        link(PC / name, inp / name)

    work = WORK / f"work_{n}"
    work.mkdir(exist_ok=True)

    ns = {"__name__": "an_time_e2e", "NB_T0": time.time()}
    nnet, analog = nb_cells()
    exec(compile(nnet, "<nnet>", "exec"), ns)
    exec(compile(analog, "<analog>", "exec"), ns)
    ns["_NNET_MIN_FREE_GB"] = 0.5

    test = pd.read_parquet(ROOT / "data/test.parquet", columns=["molecule_id"])
    ids = list(dict.fromkeys(test.molecule_id.astype(str)))[:n]
    first = pq.ParquetFile(ROOT / "data/train.parquet").read_row_group(0, columns=["normalized_smiles"])
    cand = [s for s in first.column("normalized_smiles").to_pylist() if s and 8 < len(s) < 140][:25]
    sub = pd.DataFrame({"molecule_id": ids, "smiles": [";".join(cand)] * len(ids)})
    sub.to_csv(work / "submission.csv", index=False)
    before = (work / "submission.csv").read_bytes()

    t = time.perf_counter()
    audit = ns["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=4)
    wall = time.perf_counter() - t

    out = dict(n=n, wall_s=round(wall, 1), audit=audit,
               changed=before != (work / "submission.csv").read_bytes(),
               n_rows_out=len(pd.read_csv(work / "submission.csv")))
    (WORK / f"an_time_e2e_{n}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("E2E", json.dumps(out, default=str)[:1200], flush=True)


if __name__ == "__main__":
    main(100)
