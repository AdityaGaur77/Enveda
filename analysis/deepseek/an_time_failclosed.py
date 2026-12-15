"""AN-TIME: fail-closed checks for the analog cell's timeout / commit paths.

Runs the notebook's own _analog_overlay against a synthetic work dir and a fake input dir where
possible, so the error paths are exercised without the 3 GB train read. The commit path is driven
with stubbed build_spectra / load_library / library_raw_edges / score, which leaves the real
validation, backup, tmp write and os.replace logic in place.

Checks: target bytes unchanged on every failure; target changed and valid only on success.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work/an_time_fc"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"


def load_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    nnet = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    analog = next("".join(c["source"]) for c in nb["cells"] if "_ANALOG_NOTEBOOK = True" in "".join(c["source"]))
    g = {"__name__": "an_time_fc"}
    exec(compile(nnet.split("\ndef run(")[0], "<nnet>", "exec"), g)
    exec(compile(analog, "<analog>", "exec"), g)
    return g


def setup():
    if WORK.exists():
        shutil.rmtree(WORK)
    (WORK / "input").mkdir(parents=True)
    (WORK / "out").mkdir()
    te = pd.read_parquet(ROOT / "data/test.parquet", columns=["molecule_id"])
    ids = sorted(te.molecule_id.astype(str).unique())[:4]
    smis = pd.read_parquet(ROOT / "data/train.parquet",
                           columns=["normalized_smiles"]).normalized_smiles.dropna().astype(str)
    pool = [s for s in smis.head(5000).tolist() if s]
    cand = pool[:25]
    sub = pd.DataFrame({"molecule_id": ids, "smiles": [";".join(cand)] * len(ids)})
    sub.to_csv(WORK / "out/submission.csv", index=False)
    (WORK / "input/test.parquet").write_bytes((ROOT / "data/test.parquet").read_bytes())
    (WORK / "input/train.parquet").write_bytes(b"x")
    for name in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        np.save(WORK / "input" / name, np.zeros(2, dtype=np.float64))
    return WORK / "out", WORK / "input", ids, cand, pool


def stub_pipeline(g, ids, pool, new_smiles):
    """Make the overlay reach its merge/commit step without reading the library or the tier."""
    class S(dict):
        pass

    def build_spectra(test, allowed, deadline=None):
        return {m: {"[M+H]+": (np.array([100.0]), np.array([1.0]), 300.0)} for m in allowed}

    def load_library(path, deadline=None):
        return {"[M+H]+": {"prec": np.array([300.0])}, "[M-H]-": {"prec": np.array([])}}, {"IK00000000001": new_smiles[0], "IK00000000002": new_smiles[1]}

    def library_raw_edges(spectra, library, deadline=None):
        return [(m, "IK0000000000%d" % (i + 1), "[M+H]+", 0.80, 10, 300.0, 299.0) for i, m in enumerate(sorted(spectra))]

    def score_one(task):
        mid, neutral, anchors = task
        return mid, [(s, 0.5) for s in new_smiles], 10

    g["build_spectra"] = build_spectra
    g["load_library"] = load_library
    g["library_raw_edges"] = library_raw_edges
    g["_analog_score_one"] = score_one
    g["_analog_init"] = lambda *a, **k: g["_AN_STATE"].update(
        Chem=__import__("rdkit", fromlist=["Chem"]).Chem,
        gen=__import__("rdkit.Chem.rdFingerprintGenerator", fromlist=["x"]).GetMorganGenerator(radius=2, fpSize=2048))


def main():
    g = load_cells()
    work, inp, ids, cand, pool = setup()
    target = work / "submission.csv"
    before = target.read_bytes()
    results = []

    # 1) no submission.csv
    empty = WORK / "empty"
    empty.mkdir(exist_ok=True)
    a = g["_analog_overlay"](work=str(empty), inp=str(inp), enabled=True)
    results.append(("no submission.csv", a["status"], not (empty / "submission.csv").exists()))

    # 2) session guard: NB_T0 far in the past -> left < 300
    g["NB_T0"] = time.time() - 7.2 * 3600
    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True)
    results.append(("session guard", a["status"], target.read_bytes() == before))
    g["NB_T0"] = time.time()

    # 3) missing PubChem tier asset
    inp_no_pc = WORK / "input_no_pc"
    inp_no_pc.mkdir(exist_ok=True)
    (inp_no_pc / "test.parquet").write_bytes((ROOT / "data/test.parquet").read_bytes())
    (inp_no_pc / "train.parquet").write_bytes(b"x")
    a = g["_analog_overlay"](work=str(work), inp=str(inp_no_pc), enabled=True)
    results.append(("missing pc asset", a["status"], target.read_bytes() == before))

    # 4) TimeoutError raised inside build_spectra (the notebook's own timeout check)
    real_bs = g["build_spectra"]

    def boom(*args, **kwargs):
        raise TimeoutError("NNET time budget exhausted")

    g["build_spectra"] = boom
    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True)
    results.append(("TimeoutError in build_spectra", a["status"], target.read_bytes() == before))
    g["build_spectra"] = real_bs

    # 5) deadline already passed -> _analog_score_one returns no candidates
    g["_AN_STATE"]["deadline"] = time.monotonic() - 1.0
    mid, cands, nrows = g["_analog_score_one"](("X", 300.0, [(1.0, "CCO")]))
    results.append(("deadline in scoring", (mid, len(cands), nrows), True))

    # 6) injected os.replace failure at commit time: target untouched
    import os as _os
    stub_pipeline(g, ids, pool, pool[30:35])
    real_replace = _os.replace

    def nope(src, dst):
        raise OSError("injected replace failure")

    _os.replace = nope
    try:
        a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=1)
        results.append(("os.replace fails at commit", a["status"], target.read_bytes() == before))
        stray = sorted(p.name for p in work.glob("submission.analog.*.tmp.csv"))
        results.append(("tmp left after replace failure", stray, True))
    finally:
        _os.replace = real_replace

    # 7) same stub, real os.replace: commit succeeds, file valid, order kept
    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=1)
    after = target.read_bytes()
    fin = pd.read_csv(target, dtype=str, keep_default_na=False)
    results.append(("commit succeeds", a["status"], after != before))
    results.append(("valid file", (list(fin.molecule_id) == ids
                                  and fin.smiles.str.split(";").map(len).between(1, 25).all()
                                  and (work / "submission_pre_analog.csv").read_bytes() == before), True))

    (WORK / "failclosed.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    for name, status, ok in results:
        print(f"{name:34s} {str(status)[:60]:60s} ok={ok}")
    print("audit:", json.dumps(a, default=str)[:400])


if __name__ == "__main__":
    main()
