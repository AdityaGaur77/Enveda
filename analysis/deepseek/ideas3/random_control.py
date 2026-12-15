"""Random-signal control for the ideas3 arm: is test-half +0.004 just noise?"""
import hashlib, json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"; D = f"{ROOT}/work/r1bench"
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))

def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"
def mrr25(s, y):
    s = np.asarray(s, float); order = np.argsort(-s, kind="mergesort"); ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j+1]] == s[order[i]]: j += 1
        ranks[order[i:j+1]] = (i + 1 + j + 1) / 2.0; i = j + 1
    t = np.where(np.asarray(y) == 1)[0]
    r = ranks[t[0]]
    return 0.0 if r > 25 else 1.0 / r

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
    y = np.array([int(c["truth"]) for c in cs])
    mols.append(dict(fused=z(sc)+z(glf)+z(pop), y=y, h=half(m["mid"])))

base = np.array([mrr25(r["fused"], r["y"]) for r in mols])
fitmask = np.array([r["h"] == "fit" for r in mols])
print("baseline", round(base.mean(), 5), "fit", round(base[fitmask].mean(), 5), "test", round(base[~fitmask].mean(), 5))

rng = np.random.default_rng(0)
test_fixed, test_sel, fit_sel = [], [], []
for rep in range(300):
    sigs = [rng.normal(size=len(r["y"])) for r in mols]
    d = np.zeros((len(mols), len(GRID)))
    for i, (r, s) in enumerate(zip(mols, sigs)):
        for k, lam in enumerate(GRID):
            d[i, k] = mrr25(r["fused"] + lam*z(s), r["y"]) - base[i]
    fit = d[fitmask].mean(0); test = d[~fitmask].mean(0)
    k = int(np.argmax(fit))
    fit_sel.append(fit[k]); test_sel.append(test[k])
    test_fixed.append(test[GRID.index(0.05)])
for name, v in (("test@lam0.05", test_fixed), ("selected-lam fit", fit_sel), ("selected-lam test", test_sel)):
    v = np.array(v)
    print(f"{name:20s}: mean {v.mean():+.5f}  p50 {np.percentile(v,50):+.5f}  "
          f"p95 {np.percentile(v,95):+.5f}  share>=+0.0039 {(v>=0.0039).mean():.3f}")
