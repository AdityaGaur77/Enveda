"""Turn the mini prepped data dir into exactly the files the V11 trainer expects.

Writes:
  mini/data/spec_is_tims.npy        (all ones: every mini spectrum was forced timsTOF)
  mini/data/timnp_cv500_meta.npz    (leak-free val/train masks, 99 held-out anchors)
  mini/data/top25_mini.npz          (99 x 25 same-formula candidate slates, truth first)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\mini\data")
mols = pd.read_parquet(D / "mol_meta.parquet")
sm = np.load(D / "spec_meta.npz")
n_spec = len(sm["mol_idx"])
n_mol = len(mols)

np.save(D / "spec_is_tims.npy", np.ones(n_spec, dtype=np.uint8))

is_val = (mols["split"] == "val").to_numpy()
is_train = (mols["in_train"] == 1).to_numpy() & (mols["split"] == "train")
val_mids = np.flatnonzero(is_val).astype(np.int64)
print("molecules", n_mol, "spectra", n_spec, "val anchors", len(val_mids),
      "cv-train", int(is_train.sum()), flush=True)

np.savez_compressed(
    D / "timnp_cv500_meta.npz",
    timnp_val_mids=val_mids.astype(np.int32),
    train_exclude_mask=(~is_train),
    cv_train_mask=is_train,
    paired_train_mids=np.zeros(0, dtype=np.int32),
    paired_all_mids=np.zeros(0, dtype=np.int32),
)

vc = np.load(D / "val_candidates.npz", allow_pickle=True)
top25 = np.zeros((len(val_mids), 25), dtype=np.int64)
n_same = []
for i, mid in enumerate(val_mids):
    c = vc[str(int(mid))]
    assert int(c[0]) == int(mid), "truth must be first"
    take = c[:25]
    top25[i] = take
    n_same.append(int((mols["formula"].to_numpy()[take] == mols["formula"].to_numpy()[mid]).sum()) - 1)
np.savez_compressed(
    D / "top25_mini.npz",
    val_mids=val_mids,
    val_is_enp=mols["is_np"].to_numpy()[val_mids].astype(bool),
    top25_cids=top25,
    n_same_formula_decoy=np.array(n_same),
)
print(json.dumps({
    "val_anchors": int(len(val_mids)),
    "cv_train_mols": int(is_train.sum()),
    "median_same_formula_decoys_in_slate": float(np.median(n_same)),
    "min_same_formula_decoys_in_slate": int(np.min(n_same)),
}, indent=2), flush=True)
