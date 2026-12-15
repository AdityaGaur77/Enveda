"""Smoke test of the score_one wrapper inside VT2_SRC (the exact string patch_vt2.py appends).

No scorer bank here: `_vt2_score0` is a stub returning a synthetic one-step record. The test checks the
three contract points that a patch with no runtime to test against must get right:

  1. not triggered  -> the SAME record object comes back, byte-identical (no re-scoring, no reordering);
  2. triggered      -> every parallel list is the same length, keys are unique, scores are finite;
  3. exception      -> the untouched one-step record is returned (fail closed).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
POOL = ROOT / "ext/ahmedberatozer__casmi26-v2-pool"
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from casmi import chem  # noqa: E402
from patch_vt2 import VT2_SRC  # noqa: E402

TOWER = ["CCO", "c1ccccc1", "CC(=O)O"]
CAND = ["COc1ccc(-c2nc(CSc3nc(O)c4ccccc4n3)c(C)o2)cc1",
        "CNC(=O)Nc1cnc(N2CCCCC2C)c(C)c1",
        "CC(C)CC1C(=O)NC(Cc2ccccc2)C(=O)N1"]
TARGET = 379.099


def make_record(n_window):
    n = len(CAND)
    return dict(smiles=list(CAND), keys=[chem.score_key(s) for s in CAND],
                fz=[1.0, 0.5, 0.2], prior=[0.3, 0.2, 0.1], s=[1.3, 0.7, 0.3],
                pc=[0, 1, 0], nb=[0.0, 0.0, 0.0], n_window=n_window,
                fz_mean=0.0, fz_sd=1.0, n_in_pool=0,
                tower_keys=[chem.score_key(x) for x in TOWER],
                tower_fz=[0.9, 0.4, 0.1], secs=1.0)


def build(n_window, break_pool=False):
    rec = make_record(n_window)

    def init_worker(*a, **k):
        pass

    def score_one(task):
        return task[0], rec

    bits = np.load(POOL / "fp_bits.npy")
    rng = np.random.default_rng(0)
    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, bits=bits, pool_keys=set(),
                      cfg=dict(ERR_LO=-3.0, ERR_HI=4.6, K=50)))
    exec(compile(VT2_SRC, "vt2_src", "exec"), ns)
    ns["init_worker"](None, None, str(POOL / "pool_meta.parquet"))
    if break_pool:
        ns["_W"].pop("pv_mass", None)
        ns["_W"].pop("pv_smi", None)
    task = ("test:mol", TARGET, rng.standard_normal(len(bits)).astype(np.float32), TOWER)
    return ns, rec, task


def main():
    ok = True

    # 1. gate closed
    ns, rec, task = build(n_window=10_000)
    mid, d = ns["score_one"](task)
    same = d is rec
    print(f"[{'OK' if same else 'FAIL'}] gate closed (n_window=10000): same object returned = {same}")
    ok &= same

    # 2. gate open
    ns, rec, task = build(n_window=1_500)
    mid, d = ns["score_one"](task)
    lens = {k: len(d[k]) for k in ("smiles", "keys", "fz", "prior", "s", "pc", "nb")}
    flat = len(set(lens.values())) == 1
    uniq = len(set(d["keys"])) == len(d["keys"])
    finite = all(np.isfinite(d["s"])) and all(np.isfinite(d["prior"]))
    desc = all(d["s"][i] >= d["s"][i + 1] for i in range(len(d["s"]) - 1))
    print(f"[{'OK' if flat else 'FAIL'}] gate open (n_window=1500): parallel lengths {lens}")
    print(f"[{'OK' if uniq else 'FAIL'}] keys unique = {uniq}")
    print(f"[{'OK' if finite else 'FAIL'}] s and prior finite = {finite}")
    print(f"[{'OK' if desc else 'FAIL'}] s sorted descending = {desc}")
    print(f"      vt2_rows={d['vt2_rows']} vt2_secs={d['vt2_secs']:.2f} kept={len(d['smiles'])}")
    ok &= flat and uniq and finite and desc and d["vt2_rows"] > 0

    # 3. fail closed
    ns, rec, task = build(n_window=1_500, break_pool=True)
    before = list(rec["smiles"])
    mid, d = ns["score_one"](task)
    intact = d["smiles"] == before and "vt2_rows" not in d
    print(f"[{'OK' if intact else 'FAIL'}] forced failure: one-step record untouched = {intact}")
    ok &= intact

    print("RESULT", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
