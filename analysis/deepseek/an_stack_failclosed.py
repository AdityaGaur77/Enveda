"""AN-STACKAUDIT fail-closed harness for the two add-on cells.

Loads each cell source into its own globals dict and drives `_analog_overlay` with stubs, the
same technique as an_time_failclosed.py, so every error path is exercised without the 3 GB read.
For every failure the target submission.csv must stay byte-identical; on success it must change,
keep the molecule order and round-trip. Also:

  * hedge  : _hedge_swap returns the input unchanged on None/NaN/unparseable SMILES and exceptions.
  * pick5  : _pick5_load() is False with no BUNDLE / a config without a checkpoint / a broken
             state_dict, _pick5_score_pool() returns None on any failure, and the real sanpier
             bundle produces a valid fused order (a permutation of the pool).

Writes only analysis/deepseek/work/an_stack_fc*.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
WORK = W / "an_stack_fc"
SANPIER = ROOT / "ext/sanpier__casmi-spectrum-model-v1"

sys.path.insert(0, str(ROOT / "analysis/deepseek"))


def load_cell(path):
    g = {"__name__": "an_stack_fc"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), g)
    return g


def setup(tag):
    work = WORK / tag
    if work.exists():
        shutil.rmtree(work)
    (work / "input").mkdir(parents=True)
    (work / "out").mkdir()
    te = pd.read_parquet(ROOT / "data/test.parquet", columns=["molecule_id"])
    ids = sorted(te.molecule_id.astype(str).unique())[:4]
    smis = pd.read_parquet(ROOT / "data/train.parquet",
                           columns=["normalized_smiles"]).normalized_smiles.dropna().astype(str)
    pool = [s for s in smis.head(5000).tolist() if s]
    cand = pool[:25]
    pd.DataFrame({"molecule_id": ids, "smiles": [";".join(cand)] * len(ids)}).to_csv(
        work / "out/submission.csv", index=False)
    (work / "input/test.parquet").write_bytes((ROOT / "data/test.parquet").read_bytes())
    (work / "input/train.parquet").write_bytes(b"x")
    for name in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        np.save(work / "input" / name, np.zeros(2, dtype=np.float64))
    return work / "out", work / "input", ids, cand, pool


def stub_pipeline(g, pool, new_smiles, hedge):
    def build_spectra(test, allowed, deadline=None):
        return {m: {"[M+H]+": (np.array([100.0]), np.array([1.0]), 300.0)} for m in allowed}

    def load_library(path, deadline=None):
        return ({"[M+H]+": {"prec": np.array([300.0])}, "[M-H]-": {"prec": np.array([])}},
                {"IK00000000001": new_smiles[0], "IK00000000002": new_smiles[1]})

    def library_raw_edges(spectra, library, deadline=None):
        return [(m, "IK0000000000%d" % (i + 1), "[M+H]+", 0.80, 10, 300.0, 299.0)
                for i, m in enumerate(sorted(spectra))]

    if hedge:
        def score_one(task):
            mid, neutral, anchors = task
            return mid, [(s, 0.5) for s in new_smiles], 10
    else:
        def score_one(task):
            mid, neutral, anchors, records = task
            return mid, [(s, 0.5) for s in new_smiles], 10, False

    g["build_spectra"] = build_spectra
    g["load_library"] = load_library
    g["library_raw_edges"] = library_raw_edges
    g["_analog_score_one"] = score_one
    g["_analog_init"] = lambda *a, **k: g["_AN_STATE"].update(
        Chem=__import__("rdkit", fromlist=["Chem"]).Chem,
        gen=__import__("rdkit.Chem.rdFingerprintGenerator", fromlist=["x"]).GetMorganGenerator(
            radius=2, fpSize=2048))


def run_overlay_cases(g, hedge, tag):
    # the cell files rely on the notebook for these stages; the harness supplies stubs
    g.setdefault("build_spectra", lambda test, allowed, deadline=None: {})
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    g["_AN_STATE"].update(Chem=Chem,
                          gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))
    work, inp, ids, cand, pool = setup(tag)
    target = work / "submission.csv"
    before = target.read_bytes()
    out = []

    def add(name, audit, ok, extra=""):
        out.append(dict(cell=tag, case=name, status=str(audit.get("status"))[:80],
                        bytes_kept=bool(ok), extra=str(extra)[:120]))

    empty = WORK / tag / "empty"
    empty.mkdir(exist_ok=True)
    a = g["_analog_overlay"](work=str(empty), inp=str(inp), enabled=True)
    add("no submission.csv", a, not (empty / "submission.csv").exists())

    g["NB_T0"] = time.time() - 7.2 * 3600
    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True)
    add("session guard", a, target.read_bytes() == before)
    g["NB_T0"] = time.time()

    inp_no_pc = WORK / tag / "input_no_pc"
    inp_no_pc.mkdir(exist_ok=True)
    (inp_no_pc / "test.parquet").write_bytes((ROOT / "data/test.parquet").read_bytes())
    (inp_no_pc / "train.parquet").write_bytes(b"x")
    a = g["_analog_overlay"](work=str(work), inp=str(inp_no_pc), enabled=True)
    add("missing pc asset", a, target.read_bytes() == before)

    real_bs = g["build_spectra"]
    g["build_spectra"] = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("budget"))
    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True)
    add("TimeoutError in build_spectra", a, target.read_bytes() == before)
    g["build_spectra"] = real_bs

    # empty window / NaN / unparseable rows at the scoring entry (unit level, no commit)
    real_window = g["_analog_window"]
    g["_analog_window"] = lambda neutral: []
    r = g["_analog_score_one"]((("X", 300.0, [(1.0, "CCO")]) if hedge else
                                ("X", 300.0, [(1.0, "CCO")], [])))
    add("empty window", dict(status="ok"), len(r[1]) == 0, r)

    g["_analog_window"] = lambda neutral: ["CCO", "not_a_smiles", ""]
    r = g["_analog_score_one"]((("X", float("nan"), [(1.0, "CCO")]) if hedge else
                                ("X", float("nan"), [(1.0, "CCO")], [])))
    add("NaN neutral + unparseable rows", dict(status="ok"), True, r[1][:2])
    g["_analog_window"] = real_window

    stub_pipeline(g, pool, pool[30:35], hedge)
    real_replace = os.replace
    os.replace = lambda src, dst: (_ for _ in ()).throw(OSError("injected"))
    try:
        a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=1)
        add("os.replace fails at commit", a, target.read_bytes() == before)
        stray = sorted(p.name for p in work.glob("submission.*.tmp.csv"))
        add("stray tmp after replace failure (informational)", dict(status="ok"), True, stray)
    finally:
        os.replace = real_replace

    a = g["_analog_overlay"](work=str(work), inp=str(inp), enabled=True, workers=1)
    after = target.read_bytes()
    fin = pd.read_csv(target, dtype=str, keep_default_na=False)
    add("commit succeeds", a, after != before)
    add("valid committed file", dict(status="ok"),
        list(fin.molecule_id) == ids and fin.smiles.str.split(";").map(len).between(1, 25).all())
    return out


def hedge_unit(g):
    C = g["_AN_STATE"]
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    C["Chem"] = Chem
    C["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    base = ["CCO", "CCN", "CCC", "CCCl", "CCBr"]
    out.append(("none smi unchanged", g["_hedge_swap"]([None, "CCN", "CCC"]) == [None, "CCN", "CCC"]))
    out.append(("short list unchanged", g["_hedge_swap"](["CCO", "CCN"]) == ["CCO", "CCN"]))
    out.append(("unparseable unchanged", g["_hedge_swap"](["??", "CCN", "CCC"]) == ["??", "CCN", "CCC"]))
    out.append(("normal list is a permutation", sorted(g["_hedge_swap"](base)) == sorted(base)))
    # NaN-like rank-2 entry: MolFromSmiles(nan) is None -> unchanged
    nan = float("nan")
    r = g["_hedge_swap"](["CCO", nan, "CCC"])
    out.append(("nan entry unchanged", r[0] == "CCO" and r[2] == "CCC" and r[1] != r[1]))
    return out


def pick5_model(g):
    out = []
    g["BUNDLE"] = None
    out.append(("no BUNDLE -> not loaded", g["_pick5_load"]() is False))
    g["_PICK5_W"].clear()
    tmp = WORK / "fake_bundle"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "config.json").write_text("{}", encoding="utf-8")
    g["BUNDLE"] = str(tmp)
    out.append(("config without ckpt -> not loaded", g["_pick5_load"]() is False))
    (tmp / "final_model.pt").write_bytes(b"bad")
    g["_PICK5_W"].clear()
    out.append(("bad ckpt -> not loaded", g["_pick5_load"]() is False))

    g["BUNDLE"] = str(SANPIER)
    g["_PICK5_W"].clear()
    loaded = g["_pick5_load"]()
    out.append(("sanpier bundle loads", loaded is True))
    if loaded:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        Chem.RemoveStereochemistry = Chem.RemoveStereochemistry
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        smis = pd.read_parquet(ROOT / "data/train.parquet",
                               columns=["normalized_smiles"]).normalized_smiles.dropna().astype(str)
        pool = []
        for s in smis.head(2000).tolist():
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            c = Chem.MolToSmiles(m)
            if any(c == x[2] for x in pool):
                continue
            pool.append((float(len(pool)) / 100.0, s, c))
            if len(pool) == 25:
                break
        sp = pd.read_parquet(ROOT / "work/msgpt/sim0_test.parquet").iloc[0]
        rec = [dict(mzs=sp.ms2_mzs, intensities=sp.ms2_normalized_intensities,
                    precursor_mz=sp.precursor_mz, adduct=sp.adduct,
                    ionization_mode=sp.ionization_mode, collision_energy=sp.collision_energy_ev)]
        order = g["_pick5_score_pool"](pool, rec)
        out.append(("real fused order is a permutation",
                    order is not None and sorted(order) == sorted(pool)))
        out.append(("real fused order reorders the pool",
                    order is not None and order != sorted(pool, key=lambda x: -x[0])))
        g["_PICK5_W"]["model"] = None
        out.append(("broken model -> None (fail-soft)", g["_pick5_score_pool"](pool, rec) is None))
        g["_PICK5_W"].clear()
        g["BUNDLE"] = None
    return out


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    results = []
    for name, path, hedge in (("hedge", ROOT / "analysis/deepseek/an_hedge_cell.py", True),
                              ("pick5", ROOT / "analysis/deepseek/an_pick5_cell.py", False)):
        g = load_cell(path)
        results += run_overlay_cases(g, hedge, name)
        if hedge:
            results += [dict(cell=name, case=c, status="unit", bytes_kept=ok, extra="")
                        for c, ok in hedge_unit(g)]
        else:
            results += [dict(cell=name, case=c, status="model", bytes_kept=ok, extra="")
                        for c, ok in pick5_model(g)]
    (W / "an_stack_failclosed.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    bad = [r for r in results if not r["bytes_kept"]]
    for r in results:
        print(f"{r['cell']:6s} {r['case']:38s} {r['status']:24s} ok={r['bytes_kept']} {r['extra']}")
    print("\nFAILURES", len(bad))
    for r in bad:
        print(" ", r)


if __name__ == "__main__":
    main()
