#!/usr/bin/env python3
"""V6-G_PHYS Trainer on colab2 (A100/L4):
High-Resolution Mass-Defect + Cascade Neutral-Loss Physics + 5L/256d Bond-Aware 2D GNN + Bidir MaxSim.

Advances over V5-G_PURE (6.69M, 0.5839 val1000, +0.0443 dual-domain lift on enveda-np):
  1. Fixes the 3.91 Da blind spot of all prior neural scorers via exact float32 mass-defect Fourier
     (15.6 mDa resolution), Kendrick CH2 mass defect, 23 direct precursor NL RBFs (sigma=6 mDa),
     23 cascade top-16 fragment->fragment NL RBFs, and exact precursor mass-defect phases.
  2. Supervises an 11-dim Elemental Stoichiometry + RDBE auxiliary head ([C,H,N,O,P,S,F,Cl,Br,I,RDBE])
     directly from mol_meta.parquet formulas alongside 2048-bit tautomer-canonical Morgan R2.
  3. Upgrades the 2D GNN tower from 4L/224d to 5L/256d (~8.9M params, 5-hop receptive field across fused NP rings).
  4. Adds physically realistic timsTOF calibration jitter ONLY (5 ppm scale + 1.5 mDa centroid + 0.08 log-int)
     with ZERO fake tims_grass peaks and ZERO CE masking.
  5. Fixes V5-G_PURE's refit schedule: refit_epochs = min(40, max(26, best_ep + 4)) so 100% full-data refit
     matches/beats holdout convergence on unseen external domains (kozykappa + enveda-np).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_phys_kit as kit6
import train_v4_timsclean as v4t
import train_v5_puretims as v5t


class V6PhysDataset(v5t.V5PureDataset):
    """Real-peak dataset with pre-parsed 11-dim formula/RDBE targets and physically realistic mass jitter."""

    def __init__(self, data_dir: Path, fp_file: str, max_peaks: int = 96):
        super().__init__(data_dir, fp_file=fp_file, max_peaks=max_peaks, use_v1_adducts=False)
        t0 = time.time()
        self.formula_tgt, self.formula_valid = kit6.parse_formula_targets(self.mol["formula"].values)
        self._gpu_formula_tgt = None
        self._gpu_formula_valid = None
        print(
            f"[v6-data] Parsed {int(self.formula_valid.sum()):,}/{len(self.formula_valid):,} formula+RDBE targets in {time.time()-t0:.2f}s",
            flush=True,
        )

    def pin_fps_to_device(self, device: torch.device):
        super().pin_fps_to_device(device)
        self._gpu_formula_tgt = torch.from_numpy(self.formula_tgt).to(device)
        self._gpu_formula_valid = torch.from_numpy(self.formula_valid).to(device)

    def get_formula_tensors(self, mol_ids: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._gpu_formula_tgt is not None and self._gpu_formula_tgt.device == device:
            idx = torch.as_tensor(mol_ids, device=device, dtype=torch.long)
            return self._gpu_formula_tgt[idx], self._gpu_formula_valid[idx]
        return (
            torch.from_numpy(self.formula_tgt[mol_ids]).to(device, non_blocking=True),
            torch.from_numpy(self.formula_valid[mol_ids]).to(device, non_blocking=True),
        )

    def make_batch_phys(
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
                # 1. Exact real-peak intensity jitter (casmi_spectrum_model_v1)
                it = np.clip(it * np.exp(0.08 * rng.standard_normal(n).astype(np.float32)), 1e-6, None)
                it /= max(float(it.max()), 1e-12)
                # 2. Realistic Orbitrap->timsTOF mass accuracy jitter (5 ppm cal + 1.5 mDa centroid; ZERO fake peaks!)
                ppm_scale = 1.0 + float(np.clip(rng.normal(0.0, 5.0e-6), -2.0e-5, 2.0e-5))
                prec = max(1.0, prec * ppm_scale)
                mz = np.clip(
                    mz * ppm_scale + rng.normal(0.0, 0.0015, size=n).astype(np.float32),
                    0.5,
                    None,
                )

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


def get_v6_cfg(args) -> dict:
    return {
        "seed": 20261161,
        "arch": "V6GraphPhys",
        "family": "G_PHYS",
        "fp_file": "mol_fp_v4_taut_r2_packed.npy",
        "aux_fp_bits": 2048,
        "max_peaks": 96,
        "width": 256,
        "heads": 8,
        "layers": 4,
        "embedding": 256,
        "token_dim": 96,
        "g_dim": 256,
        "g_layers": 5,
        "n_adducts": len(kit6.ADDUCTS_V4) + 1,
        "n_freq": 10,
        "n_md_freq": 6,
        "nl_sigma": 0.006,
        "cascade_topk": 16,
        "dropout": 0.15,
        "g_dropout": 0.15,
        "edge_drop": 0.08,
        "temperature": 0.10,
        "aux_weight": 0.50,
        "formula_weight": 0.25,
        "align_weight": 0.12,
        "batch_size": args.batch_size or 128,
        "hard_negatives": args.hard_negatives or 16,
        "negative_pool": 128,
        "steps_per_epoch": args.steps_per_epoch or 650,
        "lr": 3.0e-4,
        "lr_floor": 0.12,
        "weight_decay": 0.02,
        "ema_decay": 0.998,
        "val_every": 2,
        "patience": 5,
        "neg_source": "strict_same_formula_first_train_ids_only",
        "tims_grass_aug": False,
        "multi_spec_align": True,
        "mass_phys_jitter": True,
    }


def train_v6_stage(
    data: V6PhysDataset,
    gstore: v4t.GraphInRamStore,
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

    fp_bits = int(cfg["aux_fp_bits"])
    counts = np.zeros(fp_bits, dtype=np.float64)
    for st in range(0, len(train_ids), 8192):
        sub = train_ids[st : st + 8192]
        counts += np.unpackbits(data.fp_packed[sub], axis=-1)[..., :fp_bits].sum(0)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = kit6.V6GraphPhys(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'HOLDOUT'}-V6-G_PHYS"
    print(
        f"[{tag}] params={n_p/1e6:.2f}M, train_ids={len(train_ids):,}, epochs={epochs}, "
        f"g_layers={cfg['g_layers']}, g_dim={cfg['g_dim']}, nl_sigma={cfg['nl_sigma']}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.98))
    total_steps = epochs * int(cfg["steps_per_epoch"])
    warmup_steps = min(1500, max(200, int(0.05 * total_steps)))
    lr_floor = float(cfg.get("lr_floor", 0.12))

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
    patience = int(cfg.get("patience", 5))
    temp = float(cfg["temperature"])
    align_w = float(cfg.get("align_weight", 0.12))
    aux_w = float(cfg.get("aux_weight", 0.50))
    form_w = float(cfg.get("formula_weight", 0.25))

    sub_dir = out_dir / "v6_g_phys"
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
    zeros_b = torch.zeros(B, dtype=torch.long, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        losses, f_losses = [], []
        for step in range(steps_per_ep):
            if deadline is not None and time.monotonic() > deadline:
                stopped = True
                break
            pick = rng.choice(n_tr, size=B, replace=False)
            batch_mids = train_ids[pick]
            sr1, sr2, _ = v5t.sample_pair_spectra(data.by_mol, batch_mids, rng)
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

            bx1 = data.make_batch_phys(sr1, device, augment=True, rng=rng)
            bx2 = data.make_batch_phys(sr2, device, augment=True, rng=rng)
            gbatch = gstore.collate_ids(uniq_mids, device)
            pos_fp_target = data.get_fp_tensor(batch_mids, device, bits=fp_bits)
            pos_form_tgt, pos_form_val = data.get_formula_tensors(batch_mids, device)
            cand_u_ix = torch.cat([pos_u_ix.unsqueeze(1), neg_u_ix], dim=1)
            dup_rerank = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=device), dup_t], dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                g_u, h_u, aw_u, am_u = model.encode_graphs(gbatch, edge_drop=edge_drop)
                m_pos, m_neg = g_u[pos_u_ix], g_u[neg_u_ix]
                cand_h, cand_aw, cand_am, cand_g = h_u[cand_u_ix], aw_u[cand_u_ix], am_u[cand_u_ix], g_u[cand_u_ix]

                z1, pt1, pw1, pv1, aux1 = model.encode_spectra(*bx1)
                f1 = model._last_formula_pred
                z2, pt2, pw2, pv2, aux2 = model.encode_spectra(*bx2)
                f2 = model._last_formula_pred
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
                loss_rerank = (
                    0.35 * F.cross_entropy((cg1 + ms1).masked_fill(dup_rerank, float("-inf")), zeros_b)
                    + 0.35 * F.cross_entropy((cg2 + ms2).masked_fill(dup_rerank, float("-inf")), zeros_b)
                    + 0.30 * F.cross_entropy((0.5 * (cg1 + cg2 + ms1 + ms2)).masked_fill(dup_rerank, float("-inf")), zeros_b)
                )

                sim_12 = (z1 @ z2.T) / 0.10
                loss_align = 0.5 * (F.cross_entropy(sim_12, labels_b) + F.cross_entropy(sim_12.T, labels_b))
                loss_aux = F.binary_cross_entropy_with_logits(0.5 * (aux1 + aux2), pos_fp_target, pos_weight=pos_weight)

                if pos_form_val.any():
                    f_pred = 0.5 * (f1 + f2)
                    loss_form = F.smooth_l1_loss(f_pred[pos_form_val], pos_form_tgt[pos_form_val], beta=0.2)
                else:
                    loss_form = loss_glob.new_zeros(())

                loss = 0.60 * loss_glob + 0.60 * loss_rerank + align_w * loss_align + aux_w * loss_aux + form_w * loss_form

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
            f_losses.append(float(loss_form.detach()))

        if not losses:
            if refit and not final_path.is_file():
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep - 1, "cfg": cfg, "stage": "full_refit"}, final_path)
            break
        rec = {
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 4),
            "form_loss": round(float(np.mean(f_losses)), 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "secs": round(time.time() - t_ep, 1),
        }
        if refit:
            if ep % 5 == 0 or ep == epochs or stopped:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
        else:
            if ep % int(cfg.get("val_every", 2)) == 0 or ep == epochs or stopped:
                ev = v4t.evaluate_v4(ema_model, "G", data, gstore, device, cfg)
                rec.update(ev)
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
        if (not refit and ("mrr25" in rec or ep <= 3)) or (refit and (ep % 5 == 0 or ep == epochs or ep == 1 or stopped)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_clean_mrr25={best_score:.5f}, bad_evals={bad_evals})", flush=True)
            if refit:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

    return {
        "best_epoch": best_ep,
        "best_clean_mrr25": round(best_score, 5),
        "best_val_metrics": best_ev,
        "completed_epochs": len(history),
        "stopped": stopped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/content/scorer_v2_next_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v6_out"))
    ap.add_argument("--epochs", type=int, default=38)
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--hard-negatives", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=4.2)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6-G_PHYS] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_v6_cfg(args)
    sub_dir = args.out / "v6_g_phys"
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (sub_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")

    data = V6PhysDataset(args.data, fp_file=cfg["fp_file"], max_peaks=cfg["max_peaks"])
    if device.type == "cuda":
        data.pin_fps_to_device(device)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz")

    holdout_deadline = t0 + args.max_hours * (1.0 if args.no_refit else 0.50) * 3600.0
    h_res = train_v6_stage(data, gstore, cfg, args.out, device, refit=False, epochs=args.epochs, deadline=holdout_deadline)
    ev = h_res.get("best_val_metrics") or {}
    bias_ok = abs(float(ev.get("bias_gap_np", 9.9))) <= 0.12
    mrr_ok = float(ev.get("mrr25", 0.0)) >= 0.52
    go = bias_ok and mrr_ok
    summary = {"family": "G_PHYS", "holdout": h_res, "bias_gate_ok": bias_ok, "mrr_gate_ok": mrr_ok, "go_gate_passed": go}
    print(f"[GO-GATE-V6-G_PHYS] {json.dumps(summary)}", flush=True)

    if go and (not args.no_refit) and h_res["best_epoch"] > 0:
        # Fixed refit schedule: +4 epochs over holdout peak so 100% dataset converges cleanly without lr-decay truncation
        refit_ep = min(40, max(26, int(h_res["best_epoch"]) + 4))
        refit_deadline = t0 + args.max_hours * 3600.0
        r_res = train_v6_stage(data, gstore, cfg, args.out, device, refit=True, epochs=refit_ep, deadline=refit_deadline)
        summary["refit"] = r_res
        summary["refit_target_epochs"] = refit_ep

    (sub_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V6-G_PHYS] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
