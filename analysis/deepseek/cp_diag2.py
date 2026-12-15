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
print("sample SMILES per class")
for c in CLASSES:
    s = cls[cls.cls == c].smiles.drop_duplicates().head(4).tolist()
    print(" ", c, "|", "; ".join(x[:60] for x in s))

bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "smiles", "is_truth", "frag_def"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map(C)

# confusion on bench truths
truth = bh[bh.is_truth == 1].set_index("mid")
yi = truth.ci.to_numpy()
Pi = P[[midx[m] for m in truth.index]]
pred = Pi.argmax(1)
cm = np.zeros((len(CLASSES), len(CLASSES)), int)
for a, b in zip(yi, pred):
    cm[a, b] += 1
print("\nconfusion (rows gold, cols pred)")
print("            " + " ".join("%6s" % c[:6] for c in CLASSES))
for i, c in enumerate(CLASSES):
    print("%-12s" % c[:12], " ".join("%6d" % v for v in cm[i]))

# pairwise + class-rank of the truth class inside its window
pair, crank = [], []
for mid, g in bh.groupby("mid", sort=False):
    if mid not in midx or len(g) < 2:
        continue
    t = g[g.is_truth == 1]
    if len(t) != 1:
        continue
    p = P[midx[mid]]
    ti = C[t.cls.iloc[0]]
    rivals = g[g.is_truth == 0]
    rc = rivals.ci.to_numpy()
    if len(rc) == 0:
        continue
    pair.append(float((p[ti] > p[rc]).mean()))
    wc = np.unique(np.append(rc, ti))
    order = np.argsort(-p[wc])
    crank.append(int(np.where(wc[order] == ti)[0][0]) + 1)
pair = np.array(pair)
crank = np.array(crank)
print("\npairwise P(p_truthclass > p_rivalclass): mean %.3f median %.3f  (0.5 = no signal)" %
      (pair.mean(), np.median(pair)))
print("truth class posterior rank among window classes: top1 %.3f top2 %.3f mean %.2f" %
      ((crank == 1).mean(), (crank <= 2).mean(), crank.mean()))
