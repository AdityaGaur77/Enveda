import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

pairs = pd.read_parquet(OUT / "pairs.parquet")
meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
print("undirected pairs", len(pairs), "max cos", float(pairs.cos.max()))
for t in (0.5, 0.6, 0.7, 0.8):
    s = pairs[pairs.cos >= t]
    tgt = set(s.a.astype(str)) | set(s.b.astype(str))
    print(f" tau {t}: pairs {len(s)} directed {2*len(s)} targets {len(tgt)}")

# is_t_truth edges (label equals the *target's* truth)
tm = {k: canonicalize_smiles_to_ik14(str(meta.loc[k, "truth_smiles"])) for k in meta.index}
n = 0
for r in pairs.itertuples(index=False):
    a, b = str(r.a), str(r.b)
    la = canonicalize_smiles_to_ik14(str(meta.loc[a, "base_rank1"]))
    lb = canonicalize_smiles_to_ik14(str(meta.loc[b, "base_rank1"]))
    for tgt, lbl, src in ((a, lb, b), (b, la, a)):
        if lbl == tm[tgt]:
            n += 1
            print("  label==target truth:", src, "->", tgt, "cos", float(r.cos))
print("directed label==target-truth edges:", n)

# how many queries have zero admissible edge at each tau (top-5 cap)
nbr = {}
for r in pairs.itertuples(index=False):
    nbr.setdefault(str(r.a), []).append(float(r.cos))
    nbr.setdefault(str(r.b), []).append(float(r.cos))
for t in (0.5, 0.6, 0.7):
    k = sum(1 for q in meta.index if any(c >= t for c in nbr.get(q, [])))
    print(f" tau {t}: queries with >=1 edge {k} / {len(meta)}")

cfg = pd.read_parquet(OUT / "configs.parquet")
print("configs", len(cfg), cfg.groupby(["src", "agg"]).size().to_dict())
