"""Test: structure-space kNN smoothing of deep same-formula scores (GEMS/MS-AGG-style consensus, no library).
s'(c) = z(c) + lam * mean_{k nearest pool neighbours by Morgan Tanimoto} z(n).  Base z = z(cp)+z(v11) (deployed deep fusion).
Truth-present queries only. md5 fit/test split, lam/k chosen on fit, reported on test, vs >=200 fit-selected jitter draws.
"""
import hashlib, pickle, sys
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

def load():
    Q = []
    for f in ["r8_full.pkl", "r8_tims_scores_300.pkl", "r5_scores_300.pkl"]:
        for x in pickle.load(open(W + f, "rb"))["rows"]:
            if x["qk"] not in x["keys"] or len(x["keys"]) < 5:
                continue
            fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None for s in x["smiles"]]
            ok = [i for i, f_ in enumerate(fps) if f_ is not None]
            fps = [fps[i] for i in ok]
            sim = np.array([DataStructs.BulkTanimotoSimilarity(f_, fps) for f_ in fps])
            np.fill_diagonal(sim, -1)
            base = z(np.array(x["cp"], float)[ok]) + z(np.array(x["v11"], float)[ok])
            t = [i for i, j in enumerate(ok) if x["keys"][j] == x["qk"]][0]
            Q.append(dict(src=f, qk=x["qk"], base=base, sim=sim, t=t))
    return Q

def rr(score, t):
    r = 1 + (score > score[t]).sum() + 0.5 * ((score == score[t]).sum() - 1)
    return 1 / r if r <= 25 else 0.0

def smooth(q, lam, k):
    if lam == 0: return q["base"]
    nb = np.argsort(-q["sim"], axis=1)[:, :k]
    return q["base"] + lam * q["base"][nb].mean(1)

def mrr(Qs, f): return np.mean([rr(f(q), q["t"]) for q in Qs])

if __name__ == "__main__":
    Q = load()
    fit = [q for q in Q if int(hashlib.md5(q["qk"].encode()).hexdigest(), 16) % 2 == 0]
    tst = [q for q in Q if q not in fit]
    print("queries", len(Q), "fit", len(fit), "test", len(tst))
    grid = [(l, k) for l in [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0] for k in [1, 3, 5, 10]]
    res = {g: (mrr(fit, lambda q: smooth(q, *g)), mrr(tst, lambda q: smooth(q, *g))) for g in grid}
    best = max(grid, key=lambda g: res[g][0])
    print("base fit/test %.4f %.4f" % res[(0, 1)])
    print("best on fit", best, "fit/test %.4f %.4f" % res[best])
    for g in grid:
        if g[0] in (0.3, 0.5, 1.0): print(g, "%.4f %.4f" % res[g], "all %.4f" % mrr(Q, lambda q: smooth(q, *g)))
    # jitter control: same lam grid, noise instead of neighbour mean, fit-selected
    rng = np.random.default_rng(0); jt = []
    for d in range(200):
        seeds = {id(q): rng.standard_normal(len(q["base"])) for q in Q}
        jg = {l: mrr(fit, lambda q: q["base"] + l * seeds[id(q)]) for l in [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]}
        lb = max(jg, key=jg.get)
        jt.append(mrr(tst, lambda q: q["base"] + lb * seeds[id(q)]))
    jt = np.array(jt)
    print("jitter test mean %.4f p95 %.4f ; smooth test %.4f" % (jt.mean(), np.quantile(jt, 0.95), res[best][1]))
    # top1 counts
    for name, f in [("base", lambda q: q["base"]), ("smooth", lambda q: smooth(q, *best))]:
        print(name, "top1 all", sum(np.argmax(f(q)) == q["t"] for q in Q), "/", len(Q))
