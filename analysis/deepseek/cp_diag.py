"""Diagnostics: how much class information does the classifier carry inside a window,
and what class-posterior sharpness would be needed for the +0.008 / +0.015 bar?
"""
import numpy as np
import pandas as pd

from cp_classes import CLASSES
C = {c: i for i, c in enumerate(CLASSES)}

post = pd.read_parquet("analysis/deepseek/work/cp_clf_posterior.parquet")
pm = post.groupby("mid")[["p_" + c for c in CLASSES]].mean()
pm.columns = CLASSES
midx = {m: i for i, m in enumerate(pm.index)}
P = pm.to_numpy()

cls = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "smiles", "is_truth", "frag_def", "pop"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map(C)

truth = bh[bh.is_truth == 1].set_index("mid")
yi = truth.ci.to_numpy()
Pi = P[[midx[m] for m in truth.index]]

print("mean max posterior %.3f, mean entropy %.3f (max entropy %.2f)" % (
    Pi.max(1).mean(), (-(Pi * np.log(Pi + 1e-12)).sum(1)).mean(), np.log(len(CLASSES))))
print("\nper-class recall (top1) / n")
pred = Pi.argmax(1)
for c, i in C.items():
    m = yi == i
    if m.sum():
        print("  %-16s n=%4d top1=%.3f" % (c, m.sum(), (pred[m] == i).mean()))

# pairwise AUC: truth class posterior vs rival class posterior
auc_pairs, allp = [], []
for mid, g in bh.groupby("mid", sort=False):
    if mid not in midx:
        continue
    t = g[g.is_truth == 1]
    if len(t) != 1:
        continue
    p = P[midx[mid]]
    pt = p[C[t.cls.iloc[0]]]
    rivals = g[g.is_truth == 0]
    pc = p[rivals.ci.to_numpy()]
    allp.append((pt > pc).mean())
print("\npairwise: P(p_truth > p_rival) mean %.3f median %.3f" % (np.mean(allp), np.median(allp)))


# interpolation: oracle class posterior mixed with uniform at weight w
def run(w, base="frag_def", lam=1.0, seed=0):
    rs, r0s = [], []
    for mid, g in bh.groupby("mid", sort=False):
        if mid not in midx:
            continue
        t = g[g.is_truth == 1]
        if len(t) != 1:
            continue
        p = (1 - w) / len(CLASSES) + w * (np.eye(len(CLASSES))[C[t.cls.iloc[0]]])
        s = g[base].fillna(-1e9).to_numpy(float)
        b = np.argsort(-s, kind="stable")
        r0 = int(np.where(g.is_truth.to_numpy()[b] == 1)[0][0]) + 1
        s = s + lam * np.log(p[g.ci.to_numpy()] + 1e-9)
        o = np.argsort(-s, kind="stable")
        r = int(np.where(g.is_truth.to_numpy()[o] == 1)[0][0]) + 1
        rs.append(1.0 / r if r <= 25 else 0.0)
        r0s.append(1.0 / r0 if r0 <= 25 else 0.0)
    rs, r0s = np.array(rs), np.array(r0s)
    return rs.mean(), rs.mean() - r0s.mean(), (rs == 1).mean(), (r0s == 1).mean()


print("\noracle-class interpolation (frag_def, lam=1): w = confidence mass on truth class")
for w in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]:
    m, d, t1, t10 = run(w)
    print("  w=%.2f mrr %.4f delta %+0.4f top1 %.3f (base %.3f)" % (w, m, d, t1, t10))
