"""Why does the forward two-step generator miss the truth? Trace the true parents (inverse reach)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
POOL = ROOT / "ext/ahmedberatozer__casmi26-v2-pool"
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from casmi import chem, derive as D  # noqa: E402
import vt_lib as L  # noqa: E402

MIDS = sys.argv[1:] or ["gnps:CAITUXPUHRQZLS"]
TBL = L.table()
VT46 = TBL[:46]                     # the casmi.derive table = the VT0 tier
INV = {t[0]: t[3] for t in VT46}
FWD = {t[0]: t[1] for t in VT46}

bench = {m["mid"]: m for m in json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))}
pm = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "smiles", "mass"])
pool_canon = {}
for s, k in zip(pm.smiles.values, pm.key.values):
    c = L.canon_smiles(s)
    if c is not None:
        pool_canon.setdefault(c, []).append(k)
print("pool canon", len(pool_canon), flush=True)


for MID in MIDS:
    rec = bench[MID]
    truth = rec["truth_smiles"]
    precs = np.array([s["prec"] for s in rec["spectra"]], float)
    nm = chem.neutral_mass(precs, [s["adduct"] for s in rec["spectra"]])
    target = float(np.median(nm))
    print(f"\n{MID} target={target:.5f} truth_mass={rec['mass']:.5f} formula={rec['formula']}")

    tm = Chem.MolFromSmiles(truth)
    e1 = {}
    for n in INV:
        for p in L.run_one(tm, INV[n], max_products=64):
            e1.setdefault(p, set()).add(n)
    print("E1", len(e1), flush=True)

    parents = {}
    for s1, names in e1.items():
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None:
            continue
        for n in INV:
            for p in L.run_one(m1, INV[n], max_products=32):
                c = L.canon_smiles(p)
                if c in pool_canon:
                    parents.setdefault(p, []).append((sorted(names), n))
    print("true pool parents", len(parents))

    tk = chem.raw_key(truth)
    tol = max(0.003, target * 1e-5)
    for p, how in list(parents.items())[:6]:
        mp = chem.mol_props(p)
        d = target - mp[1]
        pr = D.derive(p, d, tol=tol, max_steps=2, max_per_analog=24)
        hit = any(chem.raw_key(x) == tk for x in pr)
        print(f"  parent m={mp[1]:.5f} delta={d:+.4f} npar={how[0][0]}/{how[0][1]}"
              f"  derive24 n={len(pr)} truth={hit}")
        print(f"    parent smiles {p}")
