"""Measure analytic FLOPs of one V11 training step at K=6 and K=25.

Used only to convert the measured CPU step times into a T4-hours estimate:
  T4_hours = FLOPs_per_step * steps / (achievable_T4_TFLOPS * 1e12) / 3600

Run on the mini data so nothing else has to be trusted. Uses torch's FLOP
counter (fwd+bwd counted together).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_v11_isomer_crossphys as T  # noqa: E402
import v11_isomer_crossphys_kit as kit11  # noqa: E402
import train_v4_timsclean as v4t  # noqa: E402

CFG = {"d": 256, "gnn_layers": 6, "spec_layers": 3, "cross_layers": 3,
       "n_heads": 8, "dropout": 0.10, "ppm_sigma": 8.0, "max_specs": 4, "peaks_per_spec": 32}


def main() -> None:
    D = HERE.parent / "mini" / "data"
    data = T.LightV11Data(D)
    gstore = v4t.GraphInRamStore(D / "mol_graphs_715k.npz")
    cache = np.load(D / "top25_mini.npz", allow_pickle=True)
    mids = sorted(set(int(m) for m in data.cv_train_mids[:400])
                  | set(int(c) for c in cache["top25_cids"][:8].reshape(-1)))
    frag_map, fp_map = {}, {}
    with mp.Pool(4) as pool:
        for mid, (rec, fp_u64) in pool.map(
                T._enum_worker_v11, [(m, str(data.smiles[m]), 192) for m in mids], chunksize=64):
            frag_map[mid] = rec
            fp_map[mid] = fp_u64
    iso = T.IsomerIndex(data, data.cv_train_mids, fp_map)
    rng = np.random.default_rng(20261203)

    out = {"cfg": CFG, "batch": 8, "flops": {}}
    for K in (6, 25):
        anchors = iso.sample_epoch_anchors(16, rng)
        ds = T.V11IsomerSlateDataset(anchors, data, iso, frag_map, K=K, max_specs=4,
                                     peaks_per_spec=32, max_frags=192,
                                     seed=int(rng.integers(0, 10 ** 9)))
        dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                        collate_fn=T.collate_v11_batch)
        model = kit11.V11MultiSpecIsomerCrossPhys(CFG)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        batch = next(iter(dl))
        gb = gstore.collate_ids(batch["all_cids"], torch.device("cpu"))
        sb = batch["sbatch"]
        n_anchor = batch["m_ret"].shape[0]
        with FlopCounterMode(display=False) as fc:
            logits, zs, zm = model.forward_slates(
                sb, gb, batch["m_ret"], batch["f_mass"], batch["f_cost"], batch["f_depth"],
                batch["f_valid"], K=batch["K"], edge_drop=0.05)
            loss, *_ = kit11.v11_isomer_loss(logits, batch["cvalid"], zs, zm,
                                             model.log_tau_iso, model.log_tau_glob)
            opt.zero_grad(set_to_none=True)
            loss.backward()
        total = int(fc.get_total_flops())
        out["flops"][f"K{K}"] = {"flops_per_batch": total,
                                  "anchors": int(n_anchor),
                                  "cands": int(batch["m_ret"].shape[1]),
                                  "flops_per_anchor": total / max(1, int(n_anchor))}
        print(f"K={K} anchors={n_anchor} logits={tuple(logits.shape)} "
              f"flops/batch={total/1e9:.3f}G flops/anchor={total/n_anchor/1e9:.3f}G", flush=True)
    r = out["flops"]["K25"]["flops_per_anchor"] / out["flops"]["K6"]["flops_per_anchor"]
    out["flops_per_anchor_ratio_K25_over_K6"] = round(r, 3)
    print("ratio K25/K6 =", round(r, 3), flush=True)

    # published V11 recipe: 18 epochs x 72,000 anchors
    anchors_per_run = 18 * 72000
    for tflops in (2.5, 3.5):
        h = {}
        for tag in ("K6", "K25"):
            f = out["flops"][tag]["flops_per_anchor"]
            h[tag] = round(f * anchors_per_run / (tflops * 1e12) / 3600.0, 2)
        out[f"T4_hours_at_{tflops}_TFLOPS"] = h
        print(f"@ {tflops} TFLOPS achievable: {h} hours for 18x72k", flush=True)

    (HERE / "flops.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
