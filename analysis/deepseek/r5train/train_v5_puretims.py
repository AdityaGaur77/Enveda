#!/usr/bin/env python3
"""V5-PureTims Trainer on colab2 A100:
Cleanly removes the destructive synthetic tims_grass_aug (45% random uniform fake peaks) & 20% CE-masking
that handicapped V4/V4.5 on real timsTOF spectra (enveda-np: V4.5-N256 0.5680 / G_LONG 0.5436 vs x1full 0.5758),
and replaces synthetic noise with TRUE multi-spectrum physics:
  1. Exact casmi_spectrum_model_v1 real-peak intensity jitter ONLY: it * exp(0.08 * N(0,1)).
  2. Multi-Spectrum Query Averaging (z1, z2, z_avg = norm(0.5*(z1+z2))) directly optimizing the
     exact inference-time multi-CE / multi-adduct averaged embedding objective!
  3. Cross-Spectrum Alignment Loss (symmetric InfoNCE between z1 and z2 of the SAME molecule across
     distinct collision energies & adducts) — real cross-CE/adduct invariance with ZERO fake peaks!
  4. Strict same-formula-first train_ids-only hard negatives (ZERO pool_only bias!).
  5. Two orthogonal families:
     - X2FULL (4L/256d, ~4.4M params): EXACT vt_kit_model.SpectrumCandidateModel (100% zero-code drop-in
       for BOTH VT0 and Stage 2!), exact adduct_v1_id, 180 ep holdout + full 100% refit.
     - G_PURE (4L/256d Peak + 4L/224d 2D Bond-Aware GNN + Bidir MaxSim, 6.69M params): exact V4GraphTimsClean
       (100% compatible with e108 vt_runner.py CUDA path!), 45 ep holdout + full 100% refit.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_timsclean_kit as kit
import train_v4_timsclean as v4t
import train_v45_timsclean as v45


class V5PureDataset(v45.V45Dataset):
    """Exact real-peak dataset (ZERO synthetic tims_grass noise, ZERO CE masking)."""

    def make_batch_pure(
        self,
        spec_rows: np.ndarray,
        device: torch.device,
        augment: bool = False,
        rng: np.random.Generator | None = None,
    ):
        B = len(spec_rows)
        P = self.max_peaks
        x = np.zeros((B, P, 4), dtype=np.float32)
        lens = np.zeros(B, dtype=np.int64)
        meta = np.zeros((B, 4), dtype=np.float32)
        add = self.adduct_id[spec_rows]

        ptr, pmz, pit = self.spec_ptr, self.peak_mz, self.peak_int
        for i, sr in enumerate(spec_rows):
            a, b = int(ptr[sr]), int(ptr[sr + 1])
            n = min(b - a, P)
            mz = pmz[a : a + n].astype(np.float32, copy=True)
            it = pit[a : a + n].astype(np.float32, copy=True)
            prec = float(self.prec_mz[sr])
            ce_v = float(self.ce_ev[sr])
            ce_k = float(self.ce_known[sr])

            if augment and n > 0 and rng is not None:
                # Exact casmi_spectrum_model_v1/train.py augmentation: real-peak intensity jitter ONLY!
                it = np.clip(it * np.exp(0.08 * rng.standard_normal(n).astype(np.float32)), 1e-6, None)
                it /= max(float(it.max()), 1e-12)

            x[i, :n, 0] = mz * 1e-3
            x[i, :n, 1] = np.sqrt(it)
            x[i, :n, 2] = np.log1p(100.0 * it) / math.log(101.0)
            x[i, :n, 3] = (prec - mz) * 1e-3
            lens[i] = n
            meta[i, 0] = prec * 1e-3
            meta[i, 1] = np.clip(ce_v, 0.0, 500.0) * 1e-2
            meta[i, 2] = ce_k
            meta[i, 3] = self.pol[sr]

        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(lens).to(device, non_blocking=True),
            torch.from_numpy(meta).to(device, non_blocking=True),
            torch.from_numpy(add).to(device, non_blocking=True),
        )


def get_v5_cfg(family: str, args) -> dict:
    if family == "X2FULL":
        return {
            "seed": 20261150,
            "arch": "SpectrumCandidateModel",
            "family": "X2FULL",
            "fp_file": "mol_fp_v4_taut_r2_packed.npy",
            "fp_bits": 2048,
            "max_peaks": 96,
            "min_peaks": 1,
            "width": 256,
            "heads": 8,
            "layers": 4,
            "embedding": 256,
            "dropout": 0.10,
            "temperature": 0.10,
            "aux_weight": 0.50,
            "align_weight": 0.15,
            "fp_score_weight": 2.0,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 16,
            "negative_pool": 128,
            "steps_per_epoch": args.steps_per_epoch or 650,
            "lr": 3.0e-4,
            "lr_floor": 0.15,
            "weight_decay": 0.015,
            "ema_decay": 0.998,
            "val_every": 5,
            "patience": 8,
            "neg_source": "strict_same_formula_first_train_ids_only",
            "tims_grass_aug": False,
            "multi_spec_align": True,
            "vt_native_compat": True,
        }
    if family == "G_PURE":
        cfg = v4t.get_cfg("G", args)
        cfg["seed"] = 20261151
        cfg["family"] = "G_PURE"
        cfg["val_every"] = 2
        cfg["patience"] = 8
        cfg["lr"] = 3.2e-4
        cfg["lr_floor"] = 0.12
        cfg["weight_decay"] = 0.02
        cfg["align_weight"] = 0.12
        cfg["tims_grass_aug"] = False
        cfg["multi_spec_align"] = True
        cfg["steps_per_epoch"] = args.steps_per_epoch or 650
        return cfg
    raise ValueError(f"Unknown V5 family: {family}")


def build_v5_model(family: str, cfg: dict):
    if family == "X2FULL":
        return v45.SpectrumCandidateModel(cfg)
    if family == "G_PURE":
        return kit.V4GraphTimsClean(cfg)
    raise ValueError(family)


def sample_pair_spectra(by_mol: dict[int, np.ndarray], batch_mids: np.ndarray, rng: np.random.Generator):
    B = len(batch_mids)
    sr1 = np.empty(B, dtype=np.int64)
    sr2 = np.empty(B, dtype=np.int64)
    has_pair = np.zeros(B, dtype=np.bool_)
    for i, m in enumerate(batch_mids):
        arr = by_mol[int(m)]
        k = len(arr)
        if k >= 2:
            i1 = int(rng.integers(0, k))
            i2 = int(rng.integers(0, k - 1))
            if i2 >= i1:
                i2 += 1
            sr1[i] = arr[i1]
            sr2[i] = arr[i2]
            has_pair[i] = True
        else:
            sr1[i] = arr[0]
            sr2[i] = arr[0]
    return sr1, sr2, has_pair


def train_v5_stage(
    family: str,
    data: V5PureDataset,
    gstore,
    cfg: dict,
    out_dir: Path,
    device: torch.device,
    *,
    refit: bool,
    epochs: int,
    deadline: float | None,
):
    seed = int(cfg["seed"]) + (707 if refit else 0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    train_ids = data.all_tr_mids if refit else data.train_mids
    assert (data.in_train[train_ids] == 1).all(), "BUG: pool_only in train_ids"
    pools = v4t.build_same_formula_train_pools(data.mol, train_ids, count=int(cfg["negative_pool"]))

    fp_bits = int(cfg.get("aux_fp_bits", cfg.get("fp_bits", 2048)))
    counts = np.zeros(fp_bits, dtype=np.float64)
    for st in range(0, len(train_ids), 8192):
        sub = train_ids[st : st + 8192]
        counts += np.unpackbits(data.fp_packed[sub], axis=-1)[..., :fp_bits].sum(0)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = build_v5_model(family, cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'HOLDOUT'}-V5-{family}"
    print(f"[{tag}] params={n_p/1e6:.2f}M, train_ids={len(train_ids):,}, epochs={epochs}, grass=False, multi_spec=True", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.98))
    total_steps = epochs * int(cfg["steps_per_epoch"])
    warmup_steps = min(1500, max(200, int(0.05 * total_steps)))
    lr_floor = float(cfg.get("lr_floor", 0.15))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    B = int(cfg["batch_size"])
    K_hard = int(cfg["hard_negatives"])
    steps_per_ep = int(cfg["steps_per_epoch"])
    edge_drop = float(cfg.get("edge_drop", 0.08))
    ema_decay = float(cfg.get("ema_decay", 0.998))
    patience = int(cfg.get("patience", 8))
    temp = float(cfg["temperature"])
    align_w = float(cfg.get("align_weight", 0.15))
    aux_w = float(cfg.get("aux_weight", 0.50))

    is_graph = family == "G_PURE"
    ev_fam = "G" if is_graph else "S"
    sub_dir = out_dir / f"v5_{family.lower()}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    best_path = sub_dir / "best_validation_model.pt"
    final_path = sub_dir / "final_model.pt"

    best_score = -1.0
    best_ep = 0
    best_ev = None
    bad_evals = 0
    history = []
    global_step = 0
    stopped = False
    n_tr = len(train_ids)
    labels_b = torch.arange(B, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        losses = []
        for step in range(steps_per_ep):
            if deadline is not None and time.monotonic() > deadline:
                stopped = True
                break
            pick = rng.choice(n_tr, size=B, replace=False)
            batch_mids = train_ids[pick]
            sr1, sr2, _ = sample_pair_spectra(data.by_mol, batch_mids, rng)
            negs = np.empty((B, K_hard), dtype=np.int32)
            for bi, m in enumerate(batch_mids):
                pl = pools[int(m)]
                negs[bi] = rng.choice(pl, size=K_hard, replace=(len(pl) < K_hard))

            all_mids = np.concatenate([batch_mids, negs.reshape(-1)])
            uniq_mids, inv_ix = np.unique(all_mids, return_inverse=True)
            pos_u_ix = torch.from_numpy(inv_ix[:B]).to(device, non_blocking=True)
            neg_u_ix = torch.from_numpy(inv_ix[B:].reshape(B, K_hard)).to(device, non_blocking=True)

            dup = np.isin(negs, batch_mids)
            for r in range(B):
                seen = set()
                for j in range(K_hard):
                    k = int(negs[r, j])
                    if k in seen:
                        dup[r, j] = True
                    seen.add(k)
            dup_t = torch.from_numpy(dup).to(device, non_blocking=True)

            bx1 = data.make_batch_pure(sr1, device, augment=True, rng=rng)
            bx2 = data.make_batch_pure(sr2, device, augment=True, rng=rng)
            opt.zero_grad(set_to_none=True)

            if is_graph:
                gbatch = gstore.collate_ids(uniq_mids, device)
                pos_fp_target = data.get_fp_tensor(batch_mids, device, bits=fp_bits)
                cand_u_ix = torch.cat([pos_u_ix.unsqueeze(1), neg_u_ix], dim=1)
                dup_rerank = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=device), dup_t], dim=1)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    g_u, h_u, aw_u, am_u = model.encode_graphs(gbatch, edge_drop=edge_drop)
                    m_pos, m_neg = g_u[pos_u_ix], g_u[neg_u_ix]
                    cand_h, cand_aw, cand_am, cand_g = h_u[cand_u_ix], aw_u[cand_u_ix], am_u[cand_u_ix], g_u[cand_u_ix]

                    z1, pt1, pw1, pv1, aux1 = model.encode_spectra(*bx1)
                    z2, pt2, pw2, pv2, aux2 = model.encode_spectra(*bx2)
                    z_avg = F.normalize(0.5 * (z1 + z2), dim=-1)

                    def _ret_loss(zq):
                        lp = (zq @ m_pos.T) / temp
                        ln = (torch.einsum("bd,bkd->bk", zq, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                        return F.cross_entropy(torch.cat([lp, ln], dim=1), labels_b)

                    loss_glob = 0.35 * _ret_loss(z1) + 0.35 * _ret_loss(z2) + 0.30 * _ret_loss(z_avg)

                    ms1 = model.maxsim_pair_scores(pt1, pw1, pv1, cand_h, cand_aw, cand_am)
                    ms2 = model.maxsim_pair_scores(pt2, pw2, pv2, cand_h, cand_aw, cand_am)
                    cg1 = torch.einsum("bd,bcd->bc", z1, cand_g) / temp
                    cg2 = torch.einsum("bd,bcd->bc", z2, cand_g) / temp
                    zeros_b = torch.zeros(B, dtype=torch.long, device=device)
                    loss_rerank = (
                        0.35 * F.cross_entropy((cg1 + ms1).masked_fill(dup_rerank, float("-inf")), zeros_b)
                        + 0.35 * F.cross_entropy((cg2 + ms2).masked_fill(dup_rerank, float("-inf")), zeros_b)
                        + 0.30 * F.cross_entropy((0.5 * (cg1 + cg2 + ms1 + ms2)).masked_fill(dup_rerank, float("-inf")), zeros_b)
                    )

                    sim_12 = (z1 @ z2.T) / 0.10
                    loss_align = 0.5 * (F.cross_entropy(sim_12, labels_b) + F.cross_entropy(sim_12.T, labels_b))
                    loss_aux = F.binary_cross_entropy_with_logits(0.5 * (aux1 + aux2), pos_fp_target, pos_weight=pos_weight)
                    loss = 0.60 * loss_glob + 0.60 * loss_rerank + align_w * loss_align + aux_w * loss_aux
            else:
                u_fp = data.get_fp_tensor(uniq_mids, device, bits=fp_bits)
                pos_fp_target = u_fp[pos_u_ix]
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    z1, p1 = model.encode_spectra(*bx1)
                    z2, p2 = model.encode_spectra(*bx2)
                    z_avg = F.normalize(0.5 * (z1 + z2), dim=-1)
                    u_emb = model.encode_molecules(u_fp)
                    m_pos, m_neg = u_emb[pos_u_ix], u_emb[neg_u_ix]

                    def _ret_loss(zq):
                        lp = (zq @ m_pos.T) / temp
                        ln = (torch.einsum("bd,bkd->bk", zq, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                        return F.cross_entropy(torch.cat([lp, ln], dim=1), labels_b)

                    loss_ret = 0.35 * _ret_loss(z1) + 0.35 * _ret_loss(z2) + 0.30 * _ret_loss(z_avg)
                    sim_12 = (z1 @ z2.T) / 0.10
                    loss_align = 0.5 * (F.cross_entropy(sim_12, labels_b) + F.cross_entropy(sim_12.T, labels_b))
                    loss_aux = F.binary_cross_entropy_with_logits(0.5 * (p1 + p2), pos_fp_target, pos_weight=pos_weight)
                    loss = loss_ret + align_w * loss_align + aux_w * loss_aux

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={step}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            global_step += 1

            with torch.no_grad():
                d_ema = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
            losses.append(float(loss.detach()))

        if not losses:
            if refit and not final_path.is_file():
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep - 1, "cfg": cfg, "stage": "full_refit"}, final_path)
            break
        rec = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "lr": round(float(opt.param_groups[0]["lr"]), 6), "secs": round(time.time() - t_ep, 1)}
        if refit:
            if ep % 10 == 0 or ep == epochs or stopped:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
        else:
            if ep % int(cfg.get("val_every", 5)) == 0 or ep == epochs or stopped:
                ev = v4t.evaluate_v4(ema_model, ev_fam, data, gstore, device, cfg)
                rec.update(ev)
                # Select primarily on CLEAN real-spectrum val1000 MRR@25 (not synthetic grass!)
                sel = float(ev["mrr25"])
                if sel > best_score:
                    best_score = sel
                    best_ep = ep
                    best_ev = ev
                    bad_evals = 0
                    v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "val_metrics": ev, "stage": "holdout"}, best_path)
                else:
                    bad_evals += 1
        history.append(rec)
        (sub_dir / f"{'refit' if refit else 'holdout'}_history.json").write_text(json.dumps(history, indent=2) + "\n")
        if (not refit and ("mrr25" in rec or ep <= 3)) or (refit and (ep % 10 == 0 or ep == epochs or ep == 1 or stopped)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_clean_mrr25={best_score:.5f}, bad_evals={bad_evals})", flush=True)
            if refit:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

    return {"best_epoch": best_ep, "best_clean_mrr25": round(best_score, 5), "best_val_metrics": best_ev, "completed_epochs": len(history), "stopped": stopped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["X2FULL", "G_PURE"])
    ap.add_argument("--data", type=Path, default=Path("/content/scorer_v2_next_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v5_out"))
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--hard-negatives", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=2.2)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V5-{args.family}] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_v5_cfg(args.family, args)
    epochs = args.epochs or (160 if args.family == "X2FULL" else 44)
    sub_dir = args.out / f"v5_{args.family.lower()}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (sub_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")

    use_v1_adducts = args.family == "X2FULL"
    data = V5PureDataset(args.data, fp_file=cfg["fp_file"], max_peaks=cfg["max_peaks"], use_v1_adducts=use_v1_adducts)
    if device.type == "cuda":
        data.pin_fps_to_device(device)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz") if args.family == "G_PURE" else None

    holdout_deadline = t0 + args.max_hours * (1.0 if args.no_refit else 0.52) * 3600.0
    h_res = train_v5_stage(args.family, data, gstore, cfg, args.out, device, refit=False, epochs=epochs, deadline=holdout_deadline)
    ev = h_res.get("best_val_metrics") or {}
    bias_ok = abs(float(ev.get("bias_gap_np", 9.9))) <= 0.12
    mrr_ok = float(ev.get("mrr25", 0.0)) >= 0.48
    go = bias_ok and mrr_ok
    summary = {"family": args.family, "holdout": h_res, "bias_gate_ok": bias_ok, "mrr_gate_ok": mrr_ok, "go_gate_passed": go}
    print(f"[GO-GATE-V5-{args.family}] {json.dumps(summary)}", flush=True)

    if go and (not args.no_refit) and h_res["best_epoch"] > 0:
        refit_deadline = t0 + args.max_hours * 3600.0
        r_res = train_v5_stage(args.family, data, gstore, cfg, args.out, device, refit=True, epochs=h_res["best_epoch"], deadline=refit_deadline)
        summary["refit"] = r_res

    (sub_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V5-{args.family}] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
