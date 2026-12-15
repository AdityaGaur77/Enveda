import numpy as np, pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
a = pd.read_pickle(W + "r5_scores_300.pkl")
b = pd.read_pickle(W + "r5_chunktest.pkl")
A = {r["qk"]: r for r in a["rows"]}
ok = True
for r in b["rows"]:
    qk = r["qk"]
    if qk not in A:
        print(qk, "not in reference"); continue
    ref = A[qk]
    print(qk, "n", len(r["keys"]), "vs", len(ref["keys"]),
          "keys equal", list(r["keys"]) == list(ref["keys"]))
    for m in ("v10", "v9", "cp", "v11", "san"):
        x = np.asarray(r[m], float); y = np.asarray(ref[m], float)
        if x.shape != y.shape:
            print("  ", m, "shape", x.shape, y.shape); ok = False; continue
        fin = np.isfinite(x) & np.isfinite(y)
        d = float(np.max(np.abs(x[fin] - y[fin]))) if fin.any() else 0.0
        print("  %-4s max|diff| %.3g  nan-mismatch %d" % (m, d, int((np.isfinite(x) != np.isfinite(y)).sum())))
        if d > 1e-4:
            ok = False
print("CHUNK MERGE", "OK" if ok else "MISMATCH")
