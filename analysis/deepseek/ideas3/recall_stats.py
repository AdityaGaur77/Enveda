import json, pickle, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
TOL = 0.02; HMASS = 1.007825032
SHIFT = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
         "[M+NH4]+": 1.007276, "[M+CH2O2-H]-": -1.007276,
         "[M-H2O+H]+": 1.007276 - 18.010565, "[M-H2O-H]-": -1.007276 - 18.010565,
         "[M-2H2O+H]+": 1.007276 - 36.02113}
cache = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/frag_cache.pkl", "rb"))

def match(pred, mz, shift, tol=TOL):
    base = pred + shift
    cand = np.sort(np.concatenate([base, base-HMASS, base+HMASS]))
    ok = np.zeros(len(mz), bool)
    for k, x in enumerate(mz):
        i = np.searchsorted(cand, x)
        lo = max(0, i-1); hi = min(len(cand), i+2)
        if hi > lo and np.min(np.abs(cand[lo:hi]-x)) <= tol: ok[k] = True
    return ok

b = json.load(open(f"{D}/bench_npc.json"))
recs = []
for m in b:
    sp = None
    for s in m.get("spectra") or []:
        if s.get("adduct") in SHIFT and len(s["mz"]) >= 5 and (sp is None or len(s["mz"]) > len(sp["mz"])):
            sp = s
    if sp is None: continue
    mz = np.asarray(sp["mz"], float); it = np.asarray(sp["it"], float); it = it/it.sum()
    keep = mz > 40; mz, it = mz[keep], it[keep]
    for c in m["cands"]:
        p = cache.get(c["smiles"])
        if p is None or len(p) == 0: continue
        ok = match(p, mz, SHIFT[sp["adduct"]])
        recs.append(((ok*it).sum()/it.sum(), ok.mean(), len(mz)))
r = np.array([x[0] for x in recs]); q = np.array([x[1] for x in recs])
print("candidates", len(r), "intensity recall pct", np.percentile(r,[10,25,50,75,90]).round(3),
      "mean", r.mean().round(3), "zero share", (r==0).mean().round(3))
print("peak-count recall pct", np.percentile(q,[10,25,50,75,90]).round(3), "mean", q.mean().round(3))
