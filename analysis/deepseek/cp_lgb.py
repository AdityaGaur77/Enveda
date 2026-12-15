"""Stronger light model: LightGBM multiclass on binned spectra + losses, group CV."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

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
a, b = next(iter(gkf.split(X, y, groups=tr.ik14.to_numpy())))
w = compute_sample_weight("balanced", y[a])
for cw in [None, w]:
    ds = lgb.Dataset(X[a], label=y[a], weight=cw, free_raw_data=False)
    p = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.1,
             num_leaves=31, min_data_in_leaf=20, feature_fraction=0.4,
             bagging_fraction=0.8, bagging_freq=1, num_threads=8, verbose=-1, seed=0)
    m = lgb.train(p, ds, num_boost_round=300)
    pr = m.predict(X[b]).argmax(1)
    acc = (pr == y[b]).mean()
    rec = [float((pr[y[b] == i] == i).mean()) for i in range(len(CLASSES)) if (y[b] == i).sum()]
    print("class_weight=%s acc %.3f bal_acc %.3f" % (cw is not None, acc, np.mean(rec)))
    for i, c in enumerate(CLASSES):
        msk = y[b] == i
        if msk.sum():
            print("   %-16s n=%4d recall %.3f" % (c, msk.sum(), (pr[msk] == i).mean()))
