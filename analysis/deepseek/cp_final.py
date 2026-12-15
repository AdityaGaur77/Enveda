"""Final numbers: bootstrap CIs of the measured rank deltas + simulated accuracy->gain curve."""
import json
import numpy as np
import pandas as pd
from cp_classes import CLASSES

C = {c: i for i, c in enumerate(CLASSES)}
rng = np.random.default_rng(0)
post = pd.read_parquet("analysis/deepseek/work/cp_clf_posterior.parquet")
pm = post.groupby("mid")[["p_" + c for c in CLASSES]].mean()
pm.columns = CLASSES
midx = {m: i for i, m in enumerate(pm.index)}
P = pm.to_numpy()
cls = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "smiles", "is_truth", "frag_def", "pop", "rr8", "nn_ctrl"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map(C)

M = {}
for mid, g in bh.groupby("mid", sort=False):
    if mid not in midx or len(g) < 2:
        continue
    t = g[g.is_truth == 1]
    if len(t) != 1:
        continue
    M[mid] = dict(y=g.is_truth.to_numpy(), ci=g.ci.to_numpy(), p=P[midx[mid]],
                  base={b: g[b].fillna(-1e9).to_numpy(float)
                        for b in ["frag_def", "pop", "rr8", "nn_ctrl"]})
keys = list(M)


def z(v):
    s = v.std()
    return (v - v.mean()) / (s + 1e-9) if s > 1e-9 else v * 0


def mrr_pair(base, lam, m):
    d = M[m]
    o0 = np.argsort(-d["base"][base], kind="stable")
    r0 = int(np.where(d["y"][o0] == 1)[0][0]) + 1
    s = z(d["base"][base]) + lam * np.log(d["p"][d["ci"]] + 1e-6)
    o = np.argsort(-s, kind="stable")
    r = int(np.where(d["y"][o] == 1)[0][0]) + 1
    return (1.0 / r0 if r0 <= 25 else 0.0), (1.0 / r if r <= 25 else 0.0), r0, r


print("== measured effect with bootstrap CI (2,000 resamples of molecules) ==")
res = {}
for base, lam in [("frag_def", 0.10), ("frag_def", 0.20), ("pop", 0.40), ("rr8", 0.05),
                  ("nn_ctrl", 0.10)]:
    A = np.array([mrr_pair(base, lam, m) for m in keys])
    d = A[:, 1] - A[:, 0]
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    fix = int(((A[:, 2] > 1) & (A[:, 3] == 1)).sum())
    brk = int(((A[:, 2] == 1) & (A[:, 3] > 1)).sum())
    res[f"{base}@{lam}"] = dict(n=len(d), d=float(d.mean()),
                                lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                                fix=fix, brk=brk)
    print("%-16s lam %.2f  dMRR %+0.4f [%+0.4f, %+0.4f]  fixes %d  breaks %d" %
          (base, lam, d.mean(), np.quantile(bs, .025), np.quantile(bs, .975), fix, brk))

print("\n== simulated classifier accuracy -> measured gain (frag_def, softmax posterior) ==")
print("   per-molecule correct-with-prob-q, else a random rival class; 5 draws")


def simulate(base, q, kappa, lam, draws=5):
    gain, fix, brk = [], 0, 0
    for _ in range(draws):
        ds, fs, bs_ = [], 0, 0
        for m in keys:
            d = M[m]
            o0 = np.argsort(-d["base"][base], kind="stable")
            r0 = int(np.where(d["y"][o0] == 1)[0][0]) + 1
            ti = d["ci"][d["y"] == 1][0]
            classes = np.unique(d["ci"])
            if rng.random() < q:
                pred = ti
            else:
                alt = classes[classes != ti]
                pred = int(rng.choice(alt)) if len(alt) else ti
            logits = np.zeros(len(CLASSES))
            logits[pred] = kappa
            lp = logits - logits.max()
            lse = np.log(np.exp(lp).sum())
            s = z(d["base"][base]) + lam * (lp[d["ci"]] - lse)
            o = np.argsort(-s, kind="stable")
            r = int(np.where(d["y"][o] == 1)[0][0]) + 1
            ds.append((1.0 / r if r <= 25 else 0.0) - (1.0 / r0 if r0 <= 25 else 0.0))
            fs += int(r0 > 1 and r == 1)
            bs_ += int(r0 == 1 and r > 1)
        gain.append(np.mean(ds))
        fix += fs
        brk += bs_
    return float(np.mean(gain)), fix / draws, brk / draws


sim = {}
for q in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    g, f, b = simulate("frag_def", q, 2.0, 0.3)
    sim[q] = dict(d=g, fix=f, brk=b)
    print("  q=%.1f  dMRR %+0.4f  fixes %.0f  breaks %.0f" % (q, g, f, b))

json.dump(dict(measured=res, sim={str(k): v for k, v in sim.items()}),
          open("analysis/deepseek/work/cp_final.json", "w"), indent=1)
