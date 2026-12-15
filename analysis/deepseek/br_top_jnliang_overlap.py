"""Find BR_TOP queries also excluded from every jnliang CV-train split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
q = pd.read_parquet(W / "br_top_h2o_queries.parquet")
meta = np.load(R / "analysis/deepseek/r5train/mini/data/timnp_cv500_meta.npz", allow_pickle=True)
mol = pd.read_parquet(R / "analysis/deepseek/r5train/mini/data/mol_meta.parquet")
excluded = set(mol.ik14[np.asarray(meta["train_exclude_mask"], bool)].astype(str))
keys = set(q.key.astype(str))
both = sorted(keys & excluded)
print("BR_TOP queries", len(keys), "jnliang train-excluded overlap", len(both))
print("keys", both)
(W / "br_top_h2o_jn_keys.txt").write_text("\n".join(both))
q[q.key.astype(str).isin(both)].to_parquet(W / "br_top_h2o_jn_queries.parquet", index=False)
sp = pd.read_parquet(W / "br_top_h2o_spectra.parquet")
sp[sp.key.astype(str).isin(both)].to_parquet(W / "br_top_h2o_jn_spectra.parquet", index=False)
json.dump(dict(n_br_top=len(keys), n_jnliang_excluded=len(both), keys=both),
          open(W / "br_top_h2o_jn_overlap.json", "w"), indent=1)
