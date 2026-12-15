"""Is the class learnable at all from a single spectrum? Group-split CV inside train."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupKFold

from cp_classes import mol_class, CLASSES
from cp_train import feats, stack

C = {c: i for i, c in enumerate(CLASSES)}
tr = pd.read_parquet("analysis/deepseek/work/cp_train_sample.parquet")
cmap = {s: mol_class(s) for s in tr.smiles.unique()}
tr["cls"] = tr.smiles.map(cmap)
tr = tr.sample(frac=1.0, random_state=0)
y = tr.cls.map(C).to_numpy()
X = stack([feats(r.mz, r.it, r.prec) for r in tr.itertuples(index=False)])
print("X", X.shape)

gkf = GroupKFold(n_splits=3)
for f, (a, b) in enumerate(gkf.split(X, y, groups=tr.ik14.to_numpy())):
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=30, tol=1e-4, random_state=f)
    clf.fit(X[a], y[a])
    p = clf.predict(X[b])
    acc = (p == y[b]).mean()
    print("fold", f, "n", len(b), "acc %.3f" % acc, "majority %.3f" % (np.bincount(y[b]).max() / len(b)))
    for c, i in C.items():
        m = y[b] == i
        if m.sum():
            print("   %-16s n=%4d recall %.3f" % (c, m.sum(), (p[m] == i).mean()))
