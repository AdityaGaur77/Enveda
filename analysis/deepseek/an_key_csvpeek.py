"""Peek at candidate submission CSVs: shape, dummies, identity collisions."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\formulainj\_frozen\cells")
import f47

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
paths = [
    "work/mist_cell_test/submission.csv",
    "work/klogs/casmi26-nn480-v2np/submission.csv",
    "work/sub_casmi26-v52-frag10/submission.csv",
    "kaggle/p487_out/submission.csv",
]
for rel in paths:
    p = ROOT / rel
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    lists = [str(s).split(";") for s in d.smiles]
    smis = {s for lst in lists for s in lst}
    keys = {f47.canonicalize_smiles_to_ik14(s) for s in list(smis)[:400]}
    lengths = Counter(len(lst) for lst in lists)
    print("\n==", rel, d.shape, "lengths", dict(lengths), "unique smiles", len(smis),
          "first rank1", lists[0][0][:60])
    # collision count using official identity, full lists
    ncol = ex = 0
    for lst in lists:
        offs = [f47.canonicalize_smiles_to_ik14(s) for s in lst]
        c = Counter(k for k in offs if k)
        e = len([k for k in offs if k]) - len(c)
        ncol += any(v > 1 for v in c.values())
        ex += e
    print("lists with identity collision", ncol, "excess slots", ex, "of", len(lists))
