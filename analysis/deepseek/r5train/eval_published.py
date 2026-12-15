"""Harness sanity check: score the PUBLISHED V11 checkpoint on the mini bench.

The published model was trained on train.parquet, so it has seen the mini molecules:
its number here is an UPPER reference (contaminated), not a clean baseline. It is
used only to confirm that the bench + eval path behaves (a broken harness gives
~0.15, i.e. the random floor).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_v11_isomer_crossphys as T  # noqa: E402
import v11_isomer_crossphys_kit as kit11  # noqa: E402
import train_v4_timsclean as v4t  # noqa: E402

D = HERE.parent / "mini" / "data"
CK = HERE.parent / "v11ck" / "best_validation_v11_isomercross.pt"
CFG = {"d": 256, "gnn_layers": 6, "spec_layers": 3, "cross_layers": 3,
       "n_heads": 8, "dropout": 0.10, "ppm_sigma": 8.0, "max_specs": 4, "peaks_per_spec": 32}


def main() -> None:
    data = T.LightV11Data(D)
    gstore = v4t.GraphInRamStore(D / "mol_graphs_715k.npz")
    c = np.load(D / "top25_mini.npz")
    import pandas as pd
    mols = pd.read_parquet(D / "mol_meta.parquet")
    print("mols", len(mols), "val", len(c["val_mids"]), flush=True)

    mids = sorted(set(int(m) for m in data.cv_train_mids) | set(int(x) for x in c["top25_cids"].ravel()))
    frag_map, fp_map = {}, {}
    with mp.Pool(4) as pool:
        for mid, (rec, fp_u64) in pool.map(
                T._enum_worker_v11, [(m, str(data.smiles[m]), 192) for m in mids], chunksize=64):
            frag_map[mid] = rec
            fp_map[mid] = fp_u64
    print("enumerated", len(frag_map), flush=True)

    sd = torch.load(CK, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model = kit11.V11MultiSpecIsomerCrossPhys(CFG)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("load: missing", len(missing), "unexpected", len(unexpected), flush=True)
    model.eval()
    t0 = __import__("time").time()
    ev, sc = T.evaluate_timnp_v11(model, c["val_mids"], c["val_is_enp"], c["top25_cids"],
                                  None, None, data, gstore, frag_map, torch.device("cpu"))
    print(json.dumps({"published_v11_on_mini_bench": ev, "eval_s": round(__import__("time").time() - t0, 1)}, indent=2))
    np.savez_compressed(HERE.parent / "mini" / "pub_v11_scores.npz", v11_score=sc.astype(np.float32))


if __name__ == "__main__":
    mp.freeze_support()
    main()
