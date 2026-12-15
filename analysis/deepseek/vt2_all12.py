"""All 12 one-step class-3 misses through the DEPLOYED VT2 config (VT2_SRC as patched, unmodified).

Same namespace/stubs as vt2_local_test.py; no cap overrides, so VT2_MIN / VT2_MAX_ROWS / VT2_MAX_S /
VT2_MAX_PAR / VT2_MAX_REACT are exactly what ships. Answers "what does the shipped config recover?"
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

mids = pd.read_csv(ROOT / "analysis/deepseek/out_class3/reach_twostep.csv").mid.tolist()


def load_ns():
    def init_worker(*a, **k):
        pass

    def score_one(task):
        return task[0], None

    ns = dict(np=np, time=time, init_worker=init_worker, score_one=score_one,
              _W=dict(chem=chem, pool_keys=set()))
    exec(compile(VT2_SRC, "vt2_src", "exec"), ns)
    return ns


def main():
    bench = {m["mid"]: m for m in json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))}
    ns = load_ns()
    print("deployed: VT2_MIN=%d MAX_ROWS=%d MAX_S=%.0f MAX_PAR=%d MAX_REACT=%d"
          % (ns["VT2_MIN"], ns["VT2_MAX_ROWS"], ns["VT2_MAX_S"], ns["VT2_MAX_PAR"], ns["VT2_MAX_REACT"]))
    ns["init_worker"](None, None, str(POOL / "pool_meta.parquet"))
    cfg = dict(ERR_LO=-3.0, ERR_HI=4.6, K=50)
    out = []
    for mid in mids:
        m = bench[mid]
        precs = np.array([s["prec"] for s in m["spectra"]], float)
        nm = chem.neutral_mass(precs, [s["adduct"] for s in m["spectra"]])
        target = float(np.median(nm))
        t0 = time.time()
        prods = ns["_vt2_products"](target, cfg, t0 + ns["VT2_MAX_S"])
        secs = time.time() - t0
        tk = chem.raw_key(m["truth_smiles"])
        tf = m["formula"]
        hit = False
        for p in prods:
            mp = chem.mol_props(p)
            if mp is None or mp[0] != tf:
                continue
            if chem.raw_key(p) == tk:
                hit = True
                break
        out.append(dict(mid=mid, rows=len(prods), secs=round(secs, 1), truth=int(hit)))
        print("%-42s rows=%6d %6.1fs truth_in=%s" % (mid, len(prods), secs, hit), flush=True)
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "analysis/deepseek/work/vt2_all12.csv", index=False)
    print("truth %d/%d | rows mean %.0f | secs mean %.1f max %.1f"
          % (df.truth.sum(), len(df), df.rows.mean(), df.secs.mean(), df.secs.max()))


if __name__ == "__main__":
    main()
