#!/usr/bin/env python3
"""V7-X_XINST Trainer: Orthogonal Sparse Taut-R2 Morgan Tower Partner to V7-G_XINST
(+0.05190 MRR on 206 strictly unseen real Enveda timsTOF NPs!).

Uses the exact proven V7 cross-instrument recipe:
  1. 16 paired (timsTOF, non-timsTOF) + 64 NP + 48 synthetic timsTOF per 128-mol batch
  2. Cross-Instrument Invariance Loss L_xinst (cosine + InfoNCE + formula consistency)
  3. Gradient-Reversal Instrument Discriminator (GRL, training-only, 0 inference overhead)
  4. Learned Multi-Spectrum Quality-Gated Attention Pooling (`spec_quality_head`)
  5. Live zero-leakage TimNP-CV-500 (500 real timsTOF NPs) + val1000 evaluation + auto full refit!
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
import v7_xinst_kit as kit7
import train_v4_timsclean as v4t
import train_v6_xphys as t6x
import train_v7_g_xinst as tv7


@torch.inference_mode()
def evaluate_timnp500_x(model, data: tv7.V7XInstDataset, device: torch.device, cfg: dict):
    """Evaluate V7SpecXInst on TimNP-CV-500 using ONLY real Enveda timsTOF spectra!"""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    temp = float(cfg["temperature"])
    fp_bits = int(cfg.get("fp_bits", 2048))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    mrr_u, t1_u, mrr_a, t1_a, mrr_enp_a, mrr_po_a, z_tr_np, z_po_np = [], [], [], [], [], [], [], []
    for idx_m, mid in enumerate(data.timnp_val_mids):
        im = int(mid)
        sr = data.by_mol_tims[im]
        ids = data.timnp_val_cands[im]
        fp = data.get_fp_tensor(ids, device, bits=fp_bits)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            me = model.encode_molecules(fp).float()

        z_list, p_list, q_list = [], [], []
        for st in range(0, len(sr), 128):
            sub = sr[st : st + 128]
            bx = data.make_batch_phys(sub, device, augment=False, rng=None)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                z_s, p_s, _, q_s = model.encode_spectra_with_quality(*bx)
            z_list.append(z_s.float())
            p_list.append(p_s.float())
            q_list.append(q_s.float())

        Z = torch.cat(z_list, dim=0)
        P = torch.cat(p_list, dim=0)
        Q = torch.cat(q_list, dim=0)
        w = torch.softmax(Q, dim=0)

        sc_u = ((me @ Z.mean(0)) / temp + fp_w * (fp @ P.mean(0)) / fp_bits).cpu().numpy().astype(np.float64)
        sc_a = ((me @ (w[:, None] * Z).sum(0)) / temp + fp_w * (fp @ (w[:, None] * P).sum(0)) / fp_bits).cpu().numpy().astype(np.float64)

        rk_u = 1 + int(np.sum(sc_u[1:] >= sc_u[0]))
        rk_a = 1 + int(np.sum(sc_a[1:] >= sc_a[0]))
        mrr_u.append(1.0 / rk_u if rk_u <= 25 else 0.0); t1_u.append(int(rk_u == 1))
        ma = 1.0 / rk_a if rk_a <= 25 else 0.0
        mrr_a.append(ma); t1_a.append(int(rk_a == 1))
        if data.timnp_is_enp[idx_m]:
            mrr_enp_a.append(ma)

        zs = (sc_a - sc_a.mean()) / max(float(sc_a.std()), 1e-6)
        dec_ids, dec_sc, dec_zs = ids[1:], sc_a[1:], zs[1:]
        dec_tr = data.in_train[dec_ids] == 1
        dec_po = data.in_train[dec_ids] == 0
        dec_np = data.is_np[dec_ids] == 1
        if dec_po.sum() >= 5:
            r_po = 1 + int(np.sum(dec_sc[dec_po] >= sc_a[0]))
            mrr_po_a.append(1.0 / r_po if r_po <= 25 else 0.0)
        if (dec_tr & dec_np).sum() >= 3 and (dec_po & dec_np).sum() >= 3:
            z_tr_np.append(float(dec_zs[dec_tr & dec_np].mean()))
            z_po_np.append(float(dec_zs[dec_po & dec_np].mean()))

    return {
        "timnp_mrr25_attn": round(float(np.mean(mrr_a)), 5),
        "timnp_top1_attn": round(float(np.mean(t1_a)), 4),
        "timnp_mrr25_unif": round(float(np.mean(mrr_u)), 5),
        "timnp_top1_unif": round(float(np.mean(t1_u)), 4),
        "timnp_enp_mrr25": round(float(np.mean(mrr_enp_a)), 5) if mrr_enp_a else 0.0,
        "timnp_vs_pool_only": round(float(np.mean(mrr_po_a)), 5) if mrr_po_a else 0.0,
        "timnp_bias_gap_np": round(float(np.mean(z_tr_np) - np.mean(z_po_np)), 4) if z_tr_np else 0.0,
    }


def get_v7x_cfg(args) -> dict:
    cfg = t6x.get_v6x_cfg(args)
    cfg.update(
        {
            "seed": 20261172,
            "arch": "V7SpecXInst",
            "family": "X_XINST",
            "xinst_weight": 0.25,
            "xinst_infonce_weight": 0.15,
            "xinst_form_weight": 0.10,
            "grl_weight": 0.08,
            "grl_max_lambda": 0.12,
            "grl_warmup_epochs": 10,
            "batch_n_paired": 16,
            "batch_n_np": 64,
            "val_every": 4,
            "patience": 6,
        }
    )
    return cfg


def train_v7x_stage(
    data: tv7.V7XInstDataset,
    cfg: dict,
    sub_dir: Path,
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

    train_ids = data.all_tr_mids if refit else data.cv_train_mids
    paired_ids = data.paired_all_mids if refit else data.paired_cv_mids
    assert (data.in_train[train_ids] == 1).all()

    np_ids = train_ids[data.is_np[train_ids] == 1]
    syn_ids = train_ids[data.is_np[train_ids] == 0]
    p_w = np.where(data.is_np[paired_ids] == 1, 2.5, 1.0).astype(np.float64)
    paired_probs = p_w / p_w.sum()

    pools = v4t.build_same_formula_train_pools(data.mol, train_ids, count=int(cfg["negative_pool"]))

    fp_bits = int(cfg["fp_bits"])
    counts = np.zeros(fp_bits, dtype=np.float64)
    for st in range(0, len(train_ids), 8192):
        sub = train_ids[st : st + 8192]
        counts += np.unpackbits(data.fp_packed[sub], axis=-1)[..., :fp_bits].sum(0)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = kit7.V7SpecXInst(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'CV'}-V7_X_XINST"
    print(f"[{tag}] params={n_p/1e6:.2f}M, train_ids={len(train_ids):,}, paired={len(paired_ids):,}, epochs={epochs}", flush=True)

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
    ema_decay = float(cfg.get("ema_decay", 0.998))
    patience = int(cfg.get("patience", 6))
    temp = float(cfg["temperature"])
    align_w = float(cfg.get("align_weight", 0.15))
    aux_w = float(cfg.get("aux_weight", 0.50))
    form_w = float(cfg.get("formula_weight", 0.25))
    xinst_w = float(cfg.get("xinst_weight", 0.25))
    xinst_nce_w = float(cfg.get("xinst_infonce_weight", 0.15))
    xinst_fw = float(cfg.get("xinst_form_weight", 0.10))
    grl_w = float(cfg.get("grl_weight", 0.08))
    grl_max = float(cfg.get("grl_max_lambda", 0.12))
    grl_warm_ep = max(1, int(cfg.get("grl_warmup_epochs", 10)))

    sub_dir.mkdir(parents=True, exist_ok=True)
    best_path = sub_dir / "best_validation_model.pt"
    final_path = sub_dir / "final_model.pt"

    best_sel = -1.0
    best_ep = 0
    best_ev = None
    bad_evals = 0
    history = []
    global_step = 0
    stopped = False
    labels_b = torch.arange(B, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        losses, x_losses = [], []
        grl_lam = grl_max * min(1.0, ep / float(grl_warm_ep))

        for step in range(steps_per_ep):
            if deadline is not None and time.monotonic() > deadline:
                stopped = True
                break
            batch_mids, sr1, sr2, is_xinst, t1_np, t2_np = tv7.sample_structured_batch(
                data, train_ids, paired_ids, np_ids, syn_ids, paired_probs,
                B, int(cfg["batch_n_paired"]), int(cfg["batch_n_np"]), rng,
            )
            negs = np.empty((B, K_hard), dtype=np.int32)
            for bi, m in enumerate(batch_mids):
                pl = pools[int(m)]
                negs[bi] = rng.choice(pl, size=K_hard, replace=(len(pl) < K_hard))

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
            pos_fp = data.get_fp_tensor(batch_mids, device, bits=fp_bits)
            neg_fp = data.get_fp_tensor(negs.reshape(-1), device, bits=fp_bits)
            pos_form_tgt, pos_form_val = data.get_formula_tensors(batch_mids, device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                m_pos = model.encode_molecules(pos_fp)
                m_neg = model.encode_molecules(neg_fp).view(B, K_hard, -1)

                z1, p1, f1, q1 = model.encode_spectra_with_quality(*bx1)
                z2, p2, f2, q2 = model.encode_spectra_with_quality(*bx2)
                w12 = F.softmax(torch.stack([q1, q2], dim=-1), dim=-1)
                w1, w2 = w12[:, 0:1], w12[:, 1:2]
                z_fused = F.normalize(w1 * z1 + w2 * z2, dim=-1)

                def _ret_loss(zq):
                    lp = (zq @ m_pos.T) / temp
                    ln = (torch.einsum("bd,bkd->bk", zq, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                    return F.cross_entropy(torch.cat([lp, ln], dim=1), labels_b)

                loss_ret = 0.35 * _ret_loss(z1) + 0.35 * _ret_loss(z2) + 0.30 * _ret_loss(z_fused)
                sim_12 = (z1 @ z2.T) / 0.10
                loss_align = 0.5 * (F.cross_entropy(sim_12, labels_b) + F.cross_entropy(sim_12.T, labels_b))
                loss_aux = F.binary_cross_entropy_with_logits(w1 * p1 + w2 * p2, pos_fp, pos_weight=pos_weight)

                if pos_form_val.any():
                    loss_form = F.smooth_l1_loss((0.5 * (f1 + f2))[pos_form_val], pos_form_tgt[pos_form_val], beta=0.2)
                else:
                    loss_form = loss_ret.new_zeros(())

                n_xi = int(is_xinst.sum())
                if n_xi >= 2:
                    zt, zn = z1[:n_xi], z2[:n_xi]
                    cos_loss = (1.0 - (zt * zn).sum(-1)).mean()
                    lbl_xi = torch.arange(n_xi, device=device)
                    sim_xi = (zt @ zn.T) / 0.10
                    nce_xi = 0.5 * (F.cross_entropy(sim_xi, lbl_xi) + F.cross_entropy(sim_xi.T, lbl_xi))
                    form_xi = F.smooth_l1_loss(f1[:n_xi], f2[:n_xi], beta=0.2)
                    loss_xinst = xinst_w * cos_loss + xinst_nce_w * nce_xi + xinst_fw * form_xi
                else:
                    loss_xinst = loss_ret.new_zeros(())

                t_tgt = torch.from_numpy(np.concatenate([t1_np, t2_np])).to(device, non_blocking=True)
                loss_grl = grl_w * F.binary_cross_entropy_with_logits(model.predict_instrument_grl(torch.cat([z1, z2], dim=0), grl_lam), t_tgt)

                loss = loss_ret + align_w * loss_align + aux_w * loss_aux + form_w * loss_form + loss_xinst + loss_grl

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
            x_losses.append(float(loss_xinst.detach()))

        if not losses:
            if refit and not final_path.is_file():
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep - 1, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

        rec = {
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 4),
            "xinst_loss": round(float(np.mean(x_losses)), 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "secs": round(time.time() - t_ep, 1),
        }
        if refit:
            if ep % 10 == 0 or ep == epochs or stopped:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
        else:
            if ep % int(cfg.get("val_every", 4)) == 0 or ep == epochs or stopped:
                ev500 = evaluate_timnp500_x(ema_model, data, device, cfg)
                ev1000 = v4t.evaluate_v4(ema_model, "N", data, None, device, cfg)
                ev_all = {**ev500, "val1000_mrr25": ev1000["mrr25"], "val1000_top1": ev1000["top1"], "val1000_bias_gap_np": ev1000["bias_gap_np"]}
                rec.update(ev_all)
                sel = 0.65 * float(ev500["timnp_mrr25_attn"]) + 0.35 * float(ev1000["mrr25"])
                rec["sel_score"] = round(sel, 5)
                if sel > best_sel:
                    best_sel = sel
                    best_ep = ep
                    best_ev = ev_all
                    bad_evals = 0
                    v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "val_metrics": ev_all, "stage": "cv"}, best_path)
                else:
                    bad_evals += 1
        history.append(rec)
        (sub_dir / f"{'refit' if refit else 'cv'}_history.json").write_text(json.dumps(history, indent=2) + "\n")
        if (not refit and ("timnp_mrr25_attn" in rec or ep <= 2)) or (refit and (ep % 10 == 0 or ep == epochs or ep == 1 or stopped)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_sel={best_sel:.5f}, bad_evals={bad_evals})", flush=True)
            if refit:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

    return {
        "best_epoch": best_ep,
        "best_sel_score": round(best_sel, 5),
        "best_val_metrics": best_ev,
        "completed_epochs": len(history),
        "stopped": stopped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/content/scorer_v2_next_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v7x_out"))
    ap.add_argument("--epochs", type=int, default=64)
    ap.add_argument("--steps-per-epoch", type=int, default=650)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hard-negatives", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=3.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7-X_XINST] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_v7x_cfg(args)
    sub_dir = args.out / "v7_x_xinst"
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (sub_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")

    data = tv7.V7XInstDataset(args.data, fp_file="mol_fp_v4_taut_r2_packed.npy", max_peaks=96)
    if device.type == "cuda":
        data.pin_fps_to_device(device)

    cv_res = train_v7x_stage(data, cfg, sub_dir, device, refit=False, epochs=args.epochs, deadline=t0 + args.max_hours * 0.50 * 3600.0)
    ev = cv_res.get("best_val_metrics") or {}
    go = float(ev.get("timnp_mrr25_attn", 0.0)) >= 0.55 and abs(float(ev.get("timnp_bias_gap_np", 9.9))) <= 0.15
    summary = {"cv": cv_res, "go_gate_passed": go}
    print(f"[GO-GATE-V7-X_XINST] {json.dumps(summary)}", flush=True)

    if go and cv_res["best_epoch"] > 0:
        refit_ep = min(72, max(48, int(cv_res["best_epoch"]) + 6))
        r_res = train_v7x_stage(data, cfg, sub_dir, device, refit=True, epochs=refit_ep, deadline=t0 + args.max_hours * 3600.0)
        summary["refit"] = r_res
        summary["refit_target_epochs"] = refit_ep

    (sub_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V7-X_XINST] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
