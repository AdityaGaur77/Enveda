"""Separate the two halves of the class prior:
  (a) transductive class mix of the candidate window  (TNPF-like, known flat)
  (b) spectrum information beyond the training class prior: r(c)=log p(c|spec)-log p_train(c)
Evaluated in isolation and together, with lambda tuned on half the molecules.
"""
import json
import numpy as np
import pandas as pd
from cp_classes import CLASSES

C = {c: i for i, c in enumerate(CLASSES)}
meta = json.load(open("analysis/deepseek/work/cp_clf_meta.json"))
ptr = np.array([meta["class_dist"].get(c, 1e-6) for c in CLASSES])
ptr = ptr / ptr.sum()
print("train class prior", dict(zip(CLASSES, ptr.round(3))))

post = pd.read_parquet("analysis/deepseek/work/cp_clf_posterior.parquet")
pm = post.groupby("mid")[["p_" + c for c in CLASSES]].mean()
pm.columns = CLASSES
midx = {m: i for i, m in enumerate(pm.index)}
P = pm.to_numpy()

cls = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "smiles", "is_truth", "frag_def", "pop", "rr8", "nn"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map(C)

BASES = ["frag_def", "pop", "rr8"]
terms = {}


def z(v):
    s = v.std()
    return (v - v.mean()) / (s + 1e-9) if s > 1e-9 else v * 0


# per-molecule arrays
M = {}
for mid, g in bh.groupby("mid", sort=False):
    if mid not in midx or len(g) < 2:
        continue
    t = g[g.is_truth == 1]
    if len(t) != 1:
        continue
    ci = g.ci.to_numpy()
    p = P[midx[mid]]
    cand = g[g.is_truth == 0]
    fc = np.bincount(cand.ci.to_numpy(), minlength=len(CLASSES)) + 1.0
    fc = fc / fc.sum()
    M[mid] = dict(y=g.is_truth.to_numpy(), ci=ci, p=p, fc=fc,
                  base={b: g[b].fillna(-1e9).to_numpy(float) for b in BASES})
print("molecules", len(M))
split = {m: (sum(map(ord, m)) % 2 == 0) for m in M}


def run(base, kind, lam, sub, extra=0.0):
    rs, r0s = [], []
    for m, d in M.items():
        if not sub[m]:
            continue
        lp = np.log(d["p"][d["ci"]] + 1e-6)
        lr = np.log(d["p"][d["ci"]] + 1e-6) - np.log(ptr[d["ci"]])
        lf = np.log(d["fc"][d["ci"]])
        if kind == "spec":
            t = lr
        elif kind == "mix":
            t = lf
        elif kind == "both":
            t = lr + extra * lf
        elif kind == "raw":
            t = lp
        else:
            t = 0 * lp
        s = z(d["base"][base]) + lam * t
        o = np.argsort(-s, kind="stable")
        r = int(np.where(d["y"][o] == 1)[0][0]) + 1
        o0 = np.argsort(-d["base"][base], kind="stable")
        r0 = int(np.where(d["y"][o0] == 1)[0][0]) + 1
        rs.append(1.0 / r if r <= 25 else 0.0)
        r0s.append(1.0 / r0 if r0 <= 25 else 0.0)
    rs, r0s = np.array(rs), np.array(r0s)
    return dict(n=len(rs), d=float(rs.mean() - r0s.mean()), mrr=float(rs.mean()),
                fix=int(((r0s < 1) & (rs == 1)).sum()), brk=int(((r0s == 1) & (rs < 1)).sum()))


rows = []
for base in BASES:
    for kind in ["spec", "mix", "both", "raw"]:
        for lam in [0.02, 0.05, 0.1, 0.2, 0.4]:
            tune = run(base, kind, lam, {m: not split[m] for m in M})
            ev = run(base, kind, lam, split)
            rows.append(dict(base=base, kind=kind, lam=lam, tune_d=round(tune["d"], 4),
                             eval_d=round(ev["d"], 4), eval_mrr=round(ev["mrr"], 4),
                             fix=ev["fix"], brk=ev["brk"]))
d = pd.DataFrame(rows)
print(d.to_string(index=False))
d.to_csv("analysis/deepseek/work/cp_residual.csv", index=False)
