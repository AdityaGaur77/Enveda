"""Check the 225 ties: are the two structures' predicted fragment sets really equivalent,
and does the +-1 H tolerance create the ties?"""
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
bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))

def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)

def pick(m):
    best = None
    for sp in m.get("spectra") or []:
        if sp.get("adduct") in SHIFT and len(sp["mz"]) >= 5:
            if best is None or len(sp["mz"]) > len(best["mz"]): best = sp
    return best

def match(pred, mz, shift, hvar=True, tol=TOL):
    if pred is None or len(pred) == 0: return np.zeros(len(mz), bool)
    base = pred + shift
    cand = np.sort(np.concatenate([base, base-HMASS, base+HMASS])) if hvar else np.sort(base)
    ok = np.zeros(len(mz), bool)
    for k, x in enumerate(mz):
        i = np.searchsorted(cand, x)
        lo = max(0, i-1); hi = min(len(cand), i+2)
        if hi > lo and np.min(np.abs(cand[lo:hi]-x)) <= tol: ok[k] = True
    return ok

pairs = []
for m in bench:
    s = nn.get(m["mid"]); gm = gl.get(m["mid"]) or {}
    if not s or not gm: continue
    cs = [c for c in m["cands"] if c["key"] in s]
    if len(cs) < 2 or not any(c["truth"] for c in cs): continue
    sc = np.array([s[c["key"]][2] for c in cs]); pop = np.array([c["pop"] for c in cs])
    glv = np.array([gm.get(c["smiles"], np.nan) for c in cs])
    if not np.isfinite(glv).any(): continue
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
    fused = z(sc)+z(glf)+z(pop)
    ti = next(i for i, c in enumerate(cs) if c["truth"])
    r1 = int(np.argsort(-fused, kind="mergesort")[0])
    if r1 == ti: continue
    sp = pick(m)
    if sp is None: continue
    mz = np.asarray(sp["mz"], float); it = np.asarray(sp["it"], float); it = it/it.sum()
    keep = mz > 40; mz, it = mz[keep], it[keep]
    pairs.append((m["mid"], cs[ti]["smiles"], cs[r1]["smiles"], cache[cs[ti]["smiles"]],
                  cache[cs[r1]["smiles"]], mz, it, SHIFT[sp["adduct"]]))

print("rank-1 error pairs", len(pairs))
for hvar in (True, False):
    for tol in (0.02, 0.01, 0.005):
        eq = 0; w = l = 0; d = []
        for mid, st, si, pt_, pi, mz, it, sh in pairs:
            ot = match(pt_, mz, sh, hvar, tol); oi = match(pi, mz, sh, hvar, tol)
            rec_t = (ot*it).sum()/it.sum(); rec_i = (oi*it).sum()/it.sum()
            if abs(rec_t-rec_i) < 1e-12: eq += 1
            d.append(rec_t-rec_i)
            if rec_t > rec_i+1e-12: w += 1
            elif rec_t < rec_i-1e-12: l += 1
        d = np.array(d)
        print(f"hvar={hvar} tol={tol}: tied {eq}/{len(pairs)}  truth>imp {w}  < {l}  mean {d.mean():+.5f}")

# one concrete tied pair: compare predicted mass sets
for mid, st, si, pt_, pi, mz, it, sh in pairs:
    ot = match(pt_, mz, sh, True); oi = match(pi, mz, sh, True)
    rt = (ot*it).sum()/it.sum(); ri = (oi*it).sum()/it.sum()
    if abs(rt-ri) < 1e-12 and len(pt_) and len(pi):
        print("\nexample tied pair", mid, "recall", round(rt,3), "n peaks", len(mz))
        print(" truth  ", st[:90])
        print(" impost ", si[:90])
        print(" n pred masses", len(pt_), len(pi), " sets equal?", np.array_equal(np.round(pt_,3), np.round(pi,3)))
        print(" sym diff", len(set(np.round(pt_,3)) ^ set(np.round(pi,3))), "of", len(set(np.round(pt_,3)) | set(np.round(pi,3))))
        print(" n peaks explained truth/impost", int(ot.sum()), int(oi.sum()), "of", len(mz))
        break
