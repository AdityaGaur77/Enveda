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
DELTAS = np.array([0.0, -18.010565, -36.02113, 18.010565, -27.994915, -43.989829,
                   -30.010565, -17.026549, -28.0313, -18.010565-27.994915, -18.010565-43.989829,
                   -46.00548, 2.01565, -2.01565])

def masses(pred, shift, deltas=DELTAS, hvar=True):
    base = pred[:, None] + shift + deltas[None, :]
    out = [base.ravel()]
    if hvar:
        out += [(base - HMASS).ravel(), (base + HMASS).ravel()]
    return np.sort(np.concatenate(out))

def match(pred, mz, shift):
    cand = masses(pred, shift)
    ok = np.zeros(len(mz), bool)
    for k, x in enumerate(mz):
        i = np.searchsorted(cand, x)
        lo = max(0, i-1); hi = min(len(cand), i+2)
        if hi > lo and np.min(np.abs(cand[lo:hi]-x)) <= TOL: ok[k] = True
    return ok

for name, deltas in (("none", np.array([0.0])), ("h2o", np.array([0.0, -18.010565, 18.010565])), ("full", DELTAS)):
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
            recs.append(((ok*it).sum()/it.sum(), ok.mean()))
    r = np.array([x[0] for x in recs]); q = np.array([x[1] for x in recs])
    print(name, "n", len(r), "int recall pct", np.percentile(r,[25,50,75,90]).round(3),
          "mean", r.mean().round(3), "peak recall", q.mean().round(3))
