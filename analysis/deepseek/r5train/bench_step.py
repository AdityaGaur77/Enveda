"""Interleaved step-time bench: K=6 vs K=25, same process, alternate order.

Why this and not two full runs: this box is shared (other agents' python jobs at ~1 GB
each come and go), so absolute wall times from any single run are meaningless.  Alternating
the two K values round by round inside one process makes any constant background load
cancel in the ratio.

Reports:
  * seconds per training step (fwd+bwd+opt) at bs=8 anchors
  * seconds per anchor = step/8
  * ratio K25/K6  -> multiplicative cost of the flag change
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_v11_isomer_crossphys as T  # noqa: E402
import train_v4_timsclean as v4t  # noqa: E402
import v11_isomer_crossphys_kit as kit11  # noqa: E402
import multiprocessing as mp  # noqa: E402

CFG = {"d": 256, "gnn_layers": 6, "spec_layers": 3, "cross_layers": 3,
       "n_heads": 8, "dropout": 0.10, "ppm_sigma": 8.0, "max_specs": 4, "peaks_per_spec": 32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=HERE / "mini" / "data")
    ap.add_argument("--cache", type=Path, default=HERE / "mini" / "data" / "top25_mini.npz")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    device = torch.device("cpu")
    data = T.LightV11Data(args.data_dir)
    gstore = v4t.GraphInRamStore(args.data_dir / "mol_graphs_715k.npz")
    cache = np.load(args.cache, allow_pickle=True)

    t0 = time.time()
    mids_need = sorted(set(int(m) for m in data.cv_train_mids)
                       | set(int(c) for c in cache["top25_cids"].reshape(-1)))
    frag_map, fp_map = {}, {}
    with mp.Pool(4) as pool:
        for mid, (rec, fp_u64) in pool.map(
                T._enum_worker_v11,
                [(m, str(data.smiles[m]), 192) for m in mids_need], chunksize=64):
            frag_map[mid] = rec
            fp_map[mid] = fp_u64

    torch.manual_seed(args.seed)
    model = kit11.V11MultiSpecIsomerCrossPhys(CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    iso = T.IsomerIndex(data, data.cv_train_mids, fp_map)
    anchors = iso.sample_epoch_anchors(args.bs * 8, rng)
    print(f"[bench] enumerated in {time.time()-t0:.1f}s, {len(anchors)} anchors", flush=True)

    # Materialise batches up front so the timed region is pure model work.
    batches, prep = {}, {}
    for K in (6, 25):
        r2 = np.random.default_rng(args.seed + K)          # same slate RNG logic, per-K
        tp = time.time()
        ds = T.V11IsomerSlateDataset(anchors, data, iso, frag_map, K=K,
                                     max_specs=4, peaks_per_spec=32, max_frags=192,
                                     seed=int(r2.integers(0, 1_000_000_000)))
        dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=0,
                        collate_fn=T.collate_v11_batch, drop_last=False)
        keep = []
        for i, b in enumerate(dl):
            if i >= args.rounds:
                break
            keep.append({
                "gb": gstore.collate_ids(b["all_cids"], device),
                "sb": {k: v.to(device) for k, v in b["sbatch"].items()},
                "cvalid": b["cvalid"].to(device), "m_ret": b["m_ret"].to(device),
                "f_mass": b["f_mass"].to(device), "f_cost": b["f_cost"].to(device),
                "f_depth": b["f_depth"].to(device), "f_valid": b["f_valid"].to(device),
                "K": b["K"],
            })
        batches[K] = keep
        prep[K] = round((time.time() - tp) / max(1, len(keep)), 3)

    def step(K, i):
        b = batches[K][i]
        opt.zero_grad(set_to_none=True)
        logits, zs, zm = model.forward_slates(b["sb"], b["gb"], b["m_ret"], b["f_mass"],
                                              b["f_cost"], b["f_depth"], b["f_valid"],
                                              K=b["K"], edge_drop=0.05)
        loss, _, _ = kit11.v11_isomer_loss(logits, b["cvalid"], zs, zm, model.log_tau_iso,
                                           model.log_tau_glob, w_glob=0.15, label_smoothing=0.03)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    times = {6: [], 25: []}
    for i in range(args.rounds):
        for K in (6, 25):
            model.train()
            ts = time.time()
            step(K, i)
            times[K].append(time.time() - ts)
            print(f"[bench] round {i+1} K={K}: {times[K][-1]:.2f}s", flush=True)

    med = {K: float(np.median(v)) for K, v in times.items()}
    out = {
        "bs": args.bs,
        "rounds": args.rounds,
        "step_s": {str(K): round(med[K], 2) for K in med},
        "s_per_anchor": {str(K): round(med[K] / args.bs, 3) for K in med},
        "step_s_all_rounds": {str(K): [round(x, 2) for x in times[K]] for K in med},
        "prep_s_per_batch": {str(K): prep[K] for K in prep},
        "ratio_k25_over_k6": round(med[25] / med[6], 2),
        "candidate_ratio": 25 / 6,
        "implied_exponent": round(float(np.log(med[25] / med[6]) / np.log(25 / 6)), 2),
    }
    print(json.dumps(out, indent=2), flush=True)
    (HERE / "bench_step.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
