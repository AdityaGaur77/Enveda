"""Final numbers for the ideas3 report: three ion-loss allowances, fit/test, pair direction."""
import hashlib, json, pickle, sys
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
DSETS = {
    "none": np.array([0.0]),
    "h2o": np.array([0.0, -18.010565, 18.010565]),
    "full": np.array([0.0, -18.010565, 18.010565, -36.02113, -27.994915, -43.989829,
                      -30.010565, -17.026549, -28.0313, -46.00548, 2.01565, -2.01565,
                      -18.010565 - 27.994915, -18.010565 - 43.989829]),
}
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
cache = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/frag_cache.pkl", "rb"))
bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))

def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"
def mrr25(s, y, cap=True):
    s = np.asarray(s, float); order = np.argsort(-s, kind="mergesort"); ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j+1]] == s[order[i]]: j += 1
        ranks[order[i:j+1]] = (i + 1 + j + 1) / 2.0; i = j + 1
    t = np.where(np.asarray(y) == 1)[0]
    if len(t) == 0: return 0.0
    r = ranks[t[0]]
    return 0.0 if (cap and r > 25) else 1.0 / r
def ion(pred, sh, deltas):
    base = pred[:, None] + sh + deltas[None, :]
    return np.sort(np.concatenate([base.ravel(), (base - HMASS).ravel(), (base + HMASS).ravel()]))
def match(pred, mz, sh, deltas):
    cand = ion(pred, sh, deltas); ok = np.zeros(len(mz), bool)
    for k, x in enumerate(mz):
        i = np.searchsorted(cand, x); lo = max(0, i-1); hi = min(len(cand), i+2)
        if hi > lo and np.min(np.abs(cand[lo:hi]-x)) <= TOL: ok[k] = True
    return ok

mols = []
for m in bench:
    s = nn.get(m["mid"]); gm = gl.get(m["mid"]) or {}
    if not s or not gm: continue
    cs = [c for c in m["cands"] if c["key"] in s]
    if len(cs) < 2 or not any(c["truth"] for c in cs): continue
    sc = np.array([s[c["key"]][2] for c in cs]); pop = np.array([c["pop"] for c in cs])
    glv = np.array([gm.get(c["smiles"], np.nan) for c in cs])
    if not np.isfinite(glv).any(): continue
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
    fused = z(sc) + z(glf) + z(pop)
    sp = None
    for ss in m.get("spectra") or []:
        if ss.get("adduct") in SHIFT and len(ss["mz"]) >= 5 and (sp is None or len(ss["mz"]) > len(sp["mz"])):
            sp = ss
    if sp is None: continue
    mz = np.asarray(sp["mz"], float); it = np.asarray(sp["it"], float); it = it/it.sum()
    keep = mz > 40; mz, it = mz[keep], it[keep]
    ti = int(next(i for i, c in enumerate(cs) if c["truth"]))
    mols.append(dict(mid=m["mid"], half=half(m["mid"]), fused=fused, truth=ti,
                     smis=[c["smiles"] for c in cs], mz=mz, it=it, sh=SHIFT[sp["adduct"]]))
print("molecules", len(mols), "fit", sum(r["half"]=="fit" for r in mols), "test", sum(r["half"]=="test" for r in mols))
base = np.array([mrr25(r["fused"], np.eye(len(r["fused"]))[r["truth"]]) for r in mols])
print(f"baseline MRR@25 {base.mean():.5f} fit {base[[r['half']=='fit' for r in mols]].mean():.5f} "
      f"test {base[[r['half']=='test' for r in mols]].mean():.5f}")

out = {}
for name, deltas in DSETS.items():
    sigs = []
    for r in mols:
        preds = [cache.get(s) for s in r["smis"]]
        ok = np.stack([match(p, r["mz"], r["sh"], deltas) if p is not None and len(p) else np.zeros(len(r["mz"]), bool)
                       for p in preds], 0)
        cnt = ok.sum(0); N = len(preds)
        w = r["it"] * np.log((N + 1.0) / (1.0 + cnt))
        idf = (ok * w[None, :]).sum(1) / (w.sum() + 1e-9)
        rec = (ok * r["it"][None, :]).sum(1) / (r["it"].sum() + 1e-9)
        sigs.append(dict(idf=idf, rec=rec, ok=ok))
    rec = np.concatenate([s["rec"] for s in sigs])
    print(f"\n== {name}: intensity recall mean {rec.mean():.3f} median {np.median(rec):.3f}")
    # pair direction on baseline rank-1 errors
    for key in ("idf", "rec"):
        w = l = t = 0; diffs = []
        for r, s in zip(mols, sigs):
            r1 = int(np.argsort(-r["fused"], kind="mergesort")[0])
            if r1 == r["truth"]: continue
            d = s[key][r["truth"]] - s[key][r1]
            diffs.append(d)
            if d > 1e-12: w += 1
            elif d < -1e-12: l += 1
            else: t += 1
        print(f"  {key:4s} rank-1-error pairs: truth>imp {w} < {l} = {t}  mean {np.mean(diffs):+.4f}")
    # arm
    for key in ("idf", "rec"):
        grid = []
        for lam in GRID:
            ds = []
            for r, s in zip(mols, sigs):
                sg = z(s[key]); y = np.eye(len(r["fused"]))[r["truth"]]
                ds.append(mrr25(r["fused"] + lam*sg, y) - mrr25(r["fused"], y))
            ds = np.array(ds); fit = ds[[r["half"]=="fit" for r in mols]].mean()
            tst = ds[[r["half"]=="test" for r in mols]].mean()
            grid.append((lam, fit, tst))
        lam = max(grid, key=lambda t: (t[1], -t[0]))[0]
        d = []
        w = l = 0
        for r, s in zip(mols, sigs):
            sg = z(s[key]); y = np.eye(len(r["fused"]))[r["truth"]]
            dd = mrr25(r["fused"] + lam*sg, y) - mrr25(r["fused"], y)
            if r["half"] == "test": d.append(dd)
            if dd > 1e-12: w += 1
            elif dd < -1e-12: l += 1
        d = np.array(d); rng = np.random.default_rng(0)
        boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1)
        print(f"  arm {key:4s}: frozen lam {lam:4.2f}  fit {dict((g[0],g[1]) for g in grid)[lam]:+.5f}  "
              f"test dMRR {d.mean():+.5f} CI95 [{np.percentile(boots,2.5):+.5f},{np.percentile(boots,97.5):+.5f}] W/L {w}/{l}")
        out[f"{name}_{key}"] = dict(lam=lam, grid=[dict(lam=g[0], fit=float(g[1]), test=float(g[2])) for g in grid],
                                    test_dMRR=float(d.mean()), lo=float(np.percentile(boots,2.5)),
                                    hi=float(np.percentile(boots,97.5)), W=int(w), L=int(l))
json.dump(dict(baseline=float(base.mean()), n=len(mols), out=out),
          open(f"{ROOT}/analysis/deepseek/ideas3/final_numbers.json", "w"), indent=1)
print("\nsaved final_numbers.json")
