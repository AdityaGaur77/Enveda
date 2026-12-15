"""Local run of the VT2 code that patch_vt2.py actually appends to vt_core.py.

The code under test is imported straight from patch_vt2.VT2_SRC, exec'd against a stub module
namespace (no GPU bank, no fingerprint tier): only `_W`, `init_worker` and `score_one` are stubbed.
Everything else - pool mass index, parent lookup, the transform-pair enumeration, the mass filter and
the caps - is the production string, and it runs on CPU only (RDKit reactions + numpy).

Reports per molecule: generated rows, wall seconds, and whether the bench truth (InChIKey-14) is in
the generated set.  Molecules are one-step class-3 misses from out_class3/reach_twostep.csv.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
POOL = ROOT / "ext/ahmedberatozer__casmi26-v2-pool"
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from casmi import chem  # noqa: E402
from patch_vt2 import VT2_SRC  # noqa: E402

# 5 of the 12 one-step misses in out_class3/reach_twostep.csv, spread over libs and difficulty.
MIDS = ["gnps:CAITUXPUHRQZLS", "gnps:LVDNCZLSNFMREW", "enveda-np-examples:RMMXLENWKUUMAY",
        "riken:MPDVSGSUYGUBLA", "enveda-np-examples:AQCHWTWZEMGIFD"]


def load_ns():
    def init_worker(*a, **k):     # stub, wrapped by VT2_SRC
        pass

    def score_one(task):          # stub, wrapped by VT2_SRC
        return task[0], None

    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, pool_keys=set()))
    exec(compile(VT2_SRC, "vt2_src", "exec"), ns)
    return ns


def main():
    bench = {m["mid"]: m for m in json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))}
    ns = load_ns()
    print("VT2_MIN=%d VT2_MAX_ROWS=%d VT2_MAX_S=%.0f VT2_MAX_PAR=%d VT2_MAX_REACT=%d"
          % (ns["VT2_MIN"], ns["VT2_MAX_ROWS"], ns["VT2_MAX_S"], ns["VT2_MAX_PAR"], ns["VT2_MAX_REACT"]))
    t = time.time()
    ns["init_worker"](None, None, str(POOL / "pool_meta.parquet"))
    W = ns["_W"]
    print("pool mass index: %d rows, %.1fs, CPU only" % (len(W["pv_mass"]), time.time() - t), flush=True)
    cfg = dict(ERR_LO=-3.0, ERR_HI=4.6, K=50)

    rows_out = []
    for mid in MIDS:
        m = bench[mid]
        precs = np.array([s["prec"] for s in m["spectra"]], float)
        nm = chem.neutral_mass(precs, [s["adduct"] for s in m["spectra"]])
        target = float(np.median(nm))
        t0 = time.time()
        prods = ns["_vt2_products"](target, cfg, t0 + ns["VT2_MAX_S"])
        secs = time.time() - t0
        tk = chem.raw_key(m["truth_smiles"])
        tf = m["formula"]
        hit = 0
        for p in prods:
            mp = chem.mol_props(p)
            if mp is None or mp[0] != tf:
                continue
            if chem.raw_key(p) == tk:
                hit = 1
                break
        rows_out.append(dict(mid=mid, target=round(target, 4), formula=tf, n_rows=len(prods),
                             secs=round(secs, 2), truth_in=hit))
        print("%-42s target=%.4f rows=%6d %7.2fs truth_in=%s"
              % (mid, target, len(prods), secs, bool(hit)), flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(ROOT / "analysis/deepseek/work/vt2_local.csv", index=False)
    print(df.to_string(index=False))
    print("truth %d/5 | rows mean %.0f max %d | secs mean %.1f max %.1f"
          % (df.truth_in.sum(), df.n_rows.mean(), df.n_rows.max(), df.secs.mean(), df.secs.max()))


if __name__ == "__main__":
    main()
