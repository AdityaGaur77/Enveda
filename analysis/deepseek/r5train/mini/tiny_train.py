"""Fork of train_v11_isomer_crossphys.py for a CPU tiny run (one epoch on a subsample).

Everything is imported UNCHANGED from the published training code:
  LightV11Data, IsomerIndex (negative sampler), V11IsomerSlateDataset, collate_v11_batch,
  v11_isomer_loss, evaluate_timnp_v11, _enum_worker_v11, unpack_compact_finfo_v11.

Fork differences (all hardware plumbing, none algorithmic):
  * num_workers=0 on Windows, and an explicit seed / anchor count / epoch count / K on the CLI
  * no GO-gate / no auto-refit: it just trains once and writes the bench score matrix

THE ONE CHANGE UNDER TEST is `--k 25` vs `--k 6`: the training slate width
(24 same-formula negatives per anchor instead of 5), i.e. training on the same
slate width that is actually deployed and evaluated.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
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

CFG = {"d": 256, "gnn_layers": 6, "spec_layers": 3, "cross_layers": 3,
       "n_heads": 8, "dropout": 0.10, "ppm_sigma": 8.0, "max_specs": 4, "peaks_per_spec": 32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=HERE / "data")
    ap.add_argument("--cache", type=Path, default=HERE / "data" / "top25_mini.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--anchors", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--max_eval", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    # Model-init seeding: without this, "same seed" still means a different random
    # initialisation every run (measured spread 0.547-0.618 MRR on identical config),
    # which swamps the K effect.  Fixed thread count keeps float reduction order fixed too.
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    data = T.LightV11Data(args.data_dir)
    gstore = v4t.GraphInRamStore(args.data_dir / "mol_graphs_715k.npz")
    cache = np.load(args.cache, allow_pickle=True)
    val_cache = {"val_mids": cache["val_mids"], "val_is_enp": cache["val_is_enp"],
                 "top25_cids": cache["top25_cids"], "v9_scores": None, "v10_scores": None}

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
    print(f"[tiny] enumerated {len(frag_map):,} mols in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed)          # plumbing: init must not differ between arms
    model = kit11.V11MultiSpecIsomerCrossPhys(CFG).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    iso = T.IsomerIndex(data, data.cv_train_mids, fp_map)
    rng = np.random.default_rng(args.seed)
    print(f"[tiny] params={n_par/1e6:.2f}M K={args.k} anchors/ep={args.anchors} "
          f"epochs={args.epochs} batch={args.batch} lr={args.lr} seed={args.seed}", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_lr = args.lr * (ep / 2.0) if ep <= 2 else args.lr * (
            0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 2) / max(1, args.epochs - 2))))
        for pg in opt.param_groups:
            pg["lr"] = ep_lr

        anchors = iso.sample_epoch_anchors(args.anchors, rng)
        ds = T.V11IsomerSlateDataset(anchors, data, iso, frag_map, K=args.k,
                                     max_specs=4, peaks_per_spec=32, max_frags=192,
                                     seed=int(rng.integers(0, 1_000_000_000)))
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0,
                        collate_fn=T.collate_v11_batch, drop_last=False)
        te = time.time()
        tot_l = tot_li = tot_lg = acc = 0.0
        nb = 0
        for batch in dl:
            gb = gstore.collate_ids(batch["all_cids"], device)
            sb = {k: v.to(device) for k, v in batch["sbatch"].items()}
            cval = batch["cvalid"].to(device)
            mr = batch["m_ret"].to(device)
            fm = batch["f_mass"].to(device)
            fc = batch["f_cost"].to(device)
            fd = batch["f_depth"].to(device)
            fv = batch["f_valid"].to(device)
            opt.zero_grad(set_to_none=True)
            logits, zs, zm = model.forward_slates(sb, gb, mr, fm, fc, fd, fv,
                                                  K=batch["K"], edge_drop=0.05)
            loss, li, lg = kit11.v11_isomer_loss(logits, cval, zs, zm, model.log_tau_iso,
                                                 model.log_tau_glob, w_glob=0.15, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                pred = logits.masked_fill(~cval, -1e4).argmax(dim=1)
                acc += (pred == 0).float().mean().item()
            tot_l += float(loss.item()); tot_li += float(li.item()); tot_lg += float(lg.item())
            nb += 1
            if nb % 25 == 0:
                print(f"  ep{ep} step {nb} loss {tot_l/nb:.4f} tr_acc {acc/nb:.3f} "
                      f"({time.time()-te:.1f}s)", flush=True)

        log = {"epoch": ep, "k": args.k, "steps": nb, "loss": round(tot_l/max(1, nb), 4),
               "l_iso": round(tot_li/max(1, nb), 4), "l_glob": round(tot_lg/max(1, nb), 4),
               "tr_acc": round(acc/max(1, nb), 4), "train_s": round(time.time()-te, 1)}
        ev_t = time.time()
        ev, sc = T.evaluate_timnp_v11(model, val_cache["val_mids"], val_cache["val_is_enp"],
                                      val_cache["top25_cids"], None, None,
                                      data, gstore, frag_map, device,
                                      max_mols=args.max_eval)
        log["eval_s"] = round(time.time()-ev_t, 1)
        log.update(ev)
        np.savez_compressed(args.out / f"scores_k{args.k}_s{args.seed}.npz",
                            v11_score=sc.astype(np.float32),
                            val_mids=val_cache["val_mids"],
                            top25_cids=val_cache["top25_cids"])
        print("[tiny] " + json.dumps(log), flush=True)
        (args.out / f"log_k{args.k}_s{args.seed}.json").write_text(json.dumps(log, indent=2))
        torch.save(model.state_dict(), args.out / f"model_k{args.k}_s{args.seed}.pt")


if __name__ == "__main__":
    mp.freeze_support()
    main()
