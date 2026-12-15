"""Recalibration test: temperature + transductive prior correction on the existing posterior.
p'(c) ~ p(c|spec)^T * (f_cand(c)/f_train(c))^b
score = z(base) + lam * log p'(candidate class)
T,b,lam tuned on half the molecules by hash, reported on the other half.
"""
import json
import numpy as np
import pandas as pd
from cp_classes import CLASSES

C = {c: i for i, c in enumerate(CLASSES)}
meta = json.load(open("analysis/deepseek/work/cp_clf_meta.json"))
ptr = np.array([meta["class_dist"].get(c, 1e-6) for c in CLASSES])
ptr = ptr / ptr.sum()

post = pd.read_parquet("analysis/deepseek/work/cp_clf_posterior.parquet")
pm = post.groupby("mid")[["p_" + c for c in CLASSES]].mean()
pm.columns = CLASSES
midx = {m: i for i, m in enumerate(pm.index)}
P = pm.to_numpy()

cls = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "smiles", "is_truth", "frag_def", "pop", "rr8", "nn", "nn_ctrl"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map(C)
BASES = ["frag_def", "pop", "rr8", "nn_ctrl"]

M = {}
for mid, g in bh.groupby("mid", sort=False):
    if mid not in midx or len(g) < 2:
        continue
    t = g[g.is_truth == 1]
    if len(t) != 1:
        continue
    cand = g[g.is_truth == 0]
    fc = np.bincount(cand.ci.to_numpy(), minlength=len(CLASSES)) + 0.5
    fc = fc / fc.sum()
    M[mid] = dict(y=g.is_truth.to_numpy(), ci=g.ci.to_numpy(), p=P[midx[mid]], fc=fc,
                  base={b: g[b].fillna(-1e9).to_numpy(float) for b in BASES})
print("molecules", len(M))
split = {m: (sum(map(ord, m)) % 2 == 0) for m in M}


def z(v):
    s = v.std()
    return (v - v.mean()) / (s + 1e-9) if s > 1e-9 else v * 0


def run(base, T, b, lam, sub):
    rs, r0s, pair = [], [], []
    for m, d in M.items():
        if not sub[m]:
            continue
        lp = T * np.log(d["p"][d["ci"]] + 1e-9) + b * (np.log(d["fc"][d["ci"]]) - np.log(ptr[d["ci"]]))
        s = z(d["base"][base]) + lam * lp
        o = np.argsort(-s, kind="stable")
        r = int(np.where(d["y"][o] == 1)[0][0]) + 1
        o0 = np.argsort(-d["base"][base], kind="stable")
        r0 = int(np.where(d["y"][o0] == 1)[0][0]) + 1
        rs.append(1.0 / r if r <= 25 else 0.0)
        r0s.append(1.0 / r0 if r0 <= 25 else 0.0)
    rs, r0s = np.array(rs), np.array(r0s)
    return dict(n=len(rs), d=float(rs.mean() - r0s.mean()),
                fix=int(((r0s < 1) & (rs == 1)).sum()), brk=int(((r0s == 1) & (rs < 1)).sum()))


rows = []
for base in BASES:
    for T in [0.5, 1.0, 2.0]:
        for b in [0.0, 0.5, 1.0]:
            for lam in [0.05, 0.1, 0.2, 0.4]:
                tu = run(base, T, b, lam, {m: not split[m] for m in M})
                rows.append(dict(base=base, T=T, b=b, lam=lam, tune_d=round(tu["d"], 4)))
d = pd.DataFrame(rows)
best = d.sort_values("tune_d", ascending=False).groupby("base").head(3)
print("top-3 per base on TUNE half")
print(best.to_string(index=False))
print("\nEVAL on the other half")
out = []
for _, r in best.iterrows():
    ev = run(r.base, r.T, r.b, r.lam, split)
    out.append(dict(base=r.base, T=r.T, b=r.b, lam=r.lam, eval_d=round(ev["d"], 4),
                    fix=ev["fix"], brk=ev["brk"]))
print(pd.DataFrame(out).to_string(index=False))
d.to_csv("analysis/deepseek/work/cp_recal.csv", index=False)
