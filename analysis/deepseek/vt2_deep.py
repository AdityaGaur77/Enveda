"""How expensive is *full* two-step coverage of the 5 misses the 14 s/prototype budget missed?

Same generator as vt2_proto.py, but with the profiled knobs raised (parents per delta group, reaction
budget, wall clock). The purpose is a cost floor for a runtime implementation that actually recovers
the truth, not a production setting.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
POOL = ROOT / "ext/ahmedberatozer__casmi26-v2-pool"
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from casmi import chem, derive as D  # noqa: E402
import vt2_proto as P  # noqa: E402  (reuses the exact same generator + tables)

MIDS = ["gnps:CAITUXPUHRQZLS", "gnps:SAOARDGIWWNRBU", "gnps:UOWJHJJPAKVBJE",
        "riken:MPDVSGSUYGUBLA", "enveda-np-examples:OZWKMVRBQXNZKK"]

MAX_S = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
P.MAX_PAR = int(sys.argv[2]) if len(sys.argv) > 2 else 64
P.MAX_REACT = int(sys.argv[3]) if len(sys.argv) > 3 else 1000000

print(f"MAX_S={MAX_S} MAX_PAR={P.MAX_PAR} MAX_REACT={P.MAX_REACT}", flush=True)
rows = []
for mid in MIDS:
    rec = P.bench[mid]
    precs = np.array([s["prec"] for s in rec["spectra"]], float)
    nm = chem.neutral_mass(precs, [s["adduct"] for s in rec["spectra"]])
    target = float(np.median(nm))
    t0 = time.time()
    prods, npar, nreact = P.products(target, t0 + MAX_S)
    secs = time.time() - t0
    tk = chem.raw_key(rec["truth_smiles"])
    tf = rec["formula"]
    hit = 0
    for p in prods:
        mp = chem.mol_props(p)
        if mp and mp[0] == tf and chem.raw_key(p) == tk:
            hit = 1
            break
    rows.append(dict(mid=mid, rows=len(prods), secs=round(secs, 1), parents=npar,
                     react=nreact, truth=hit))
    print(f"{mid:44s} rows={len(prods):6d} {secs:7.1f}s par={npar:6d} react={nreact:7d} truth={hit}",
          flush=True)

print(json.dumps(rows, indent=1))
print("truth", sum(r["truth"] for r in rows), "/", len(rows),
      "| mean secs", round(np.mean([r["secs"] for r in rows]), 1),
      "| max secs", max(r["secs"] for r in rows))
