"""Train a light spectrum -> compound-class classifier (SGD logistic, binned peaks),
group-leak-free: every hardbench InChIKey-14 group is excluded from training.

Outputs analysis/deepseek/work/cp_clf_posterior.parquet : per (mid, spec) posterior
        analysis/deepseek/work/cp_clf_meta.json
"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from rdkit import RDLogger

from cp_classes import mol_class, CLASSES

RDLogger.DisableLog("rdApp.*")
C = {c: i for i, c in enumerate(CLASSES)}
NB_MZ = 1000     # 1 Da bins, 1..1000
NB_LOSS = 500    # neutral loss 0..500
DIM = NB_MZ + NB_LOSS + 1  # + num_peaks bucket


def feats(mz, it, prec, mass_flag=False):
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        return sparse.csr_matrix((1, DIM))
    keep = (mz > 0) & (mz <= NB_MZ) & np.isfinite(it) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return sparse.csr_matrix((1, DIM))
    it = np.sqrt(it)
    it = it / (it.sum() + 1e-9)
    b = np.floor(mz).astype(int)
    v = np.bincount(b, weights=it, minlength=NB_MZ + 1)[:NB_MZ]
    loss = prec - mz
    lm = (loss >= 0) & (loss <= NB_LOSS)
    if lm.sum():
        lb = np.floor(loss[lm]).astype(int)
        lv = np.bincount(lb, weights=it[lm], minlength=NB_LOSS + 1)[:NB_LOSS]
    else:
        lv = np.zeros(NB_LOSS)
    row = np.concatenate([v, lv, [min(np.log1p(len(mz)) / 6.0, 1.0)]])
    nz = row > 0
    return sparse.csr_matrix((row[nz], np.where(nz)[0], [0, nz.sum()]), shape=(1, DIM))


def stack(rows):
    return sparse.vstack(rows).tocsr()


def main():
    bench_mols = pd.read_parquet("work/hardbench/bench_hard_mols.parquet", columns=["key"])
    bench_keys = set(bench_mols.key)
    print("bench keys", len(bench_keys))

    # ---- sample one spectrum per IK14 outside the bench groups -----------------
    pf = pq.ParquetFile("data/train.parquet")
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode",
            "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    keep_rows, seen = [], set()
    for bi, batch in enumerate(pf.iter_batches(batch_size=250_000, columns=cols)):
        d = batch.to_pandas()
        d = d[~d.inchikey14.isin(bench_keys)]
        # deterministic thinning on the first two hex chars of the key, then dedupe by ik14
        d = d[d.inchikey14.str[0:2].map(lambda s: (ord(s[0]) * 31 + ord(s[1])) % 13 == 0)]
        for r in d.itertuples(index=False):
            if r.inchikey14 in seen:
                continue
            seen.add(r.inchikey14)
            keep_rows.append(r)
        del d
    print("training structures", len(keep_rows))
    tr = pd.DataFrame(keep_rows, columns=["ik14", "smiles", "lib", "mode", "prec", "mz", "it"])
    tr.to_parquet("analysis/deepseek/work/cp_train_sample.parquet", index=False)

    uniq = tr[["smiles"]].drop_duplicates()
    uniq["cls"] = [mol_class(s) for s in uniq.smiles]
    cmap = dict(zip(uniq.smiles, uniq.cls))
    tr["cls"] = tr.smiles.map(cmap)
    y = tr.cls.map(C).to_numpy()
    print("class dist (structures)")
    print(tr.cls.value_counts(normalize=True).round(4).to_string())

    X = stack([feats(r.mz, r.it, r.prec) for r in tr.itertuples(index=False)])
    print("X", X.shape, "nnz/row", X.nnz / X.shape[0])

    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=25, tol=1e-4,
                        random_state=0, n_jobs=-1)
    clf.fit(X, y)
    print("train acc", (clf.predict(X) == y).mean())

    # ---- score bench spectra ---------------------------------------------------
    bs = pd.read_parquet("work/hardbench/bench_hard_spectra.parquet",
                         columns=["mid", "spec", "prec", "mz", "it", "mode"])
    Xb = stack([feats(r.mz, r.it, r.prec) for r in bs.itertuples(index=False)])
    P = clf.predict_proba(Xb)
    out = bs[["mid", "spec"]].copy()
    for i, c in enumerate(CLASSES):
        out["p_" + c] = P[:, i]
    out.to_parquet("analysis/deepseek/work/cp_clf_posterior.parquet", index=False)

    # ---- bench accuracy (truth class known) -----------------------------------
    bc = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
    truth = bc[bc.is_truth == 1][["mid", "cls"]].rename(columns={"cls": "tcls"})
    post = out.groupby("mid")[[("p_" + c) for c in CLASSES]].mean()
    post.columns = CLASSES
    ev = truth.set_index("mid").join(post, how="inner")
    yt = ev.tcls.map(C).to_numpy()
    pt = ev[CLASSES].to_numpy()
    pred = pt.argmax(1)
    top1 = float((pred == yt).mean())
    top2 = float(np.mean([yt[i] in np.argsort(-pt[i])[:2] for i in range(len(yt))]))
    nll = float(-np.mean(np.log(pt[np.arange(len(yt)), yt] + 1e-9)))
    py = np.bincount(yt, minlength=len(CLASSES)) / len(yt)
    base = float(py.max())
    # window-normalised: truth posterior vs the window's class base rate is in cp_rank
    print("BENCH n=%d top1 %.4f (majority %.4f) top2 %.4f nll %.4f" % (len(yt), top1, base, top2, nll))
    meta = dict(n_train=len(tr), top1=top1, majority=base, top2=top2, nll=nll,
                classes=CLASSES, class_dist=tr.cls.value_counts(normalize=True).round(4).to_dict())
    json.dump(meta, open("analysis/deepseek/work/cp_clf_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
