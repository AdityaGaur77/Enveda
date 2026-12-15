#!/usr/bin/env python3
"""V4.5-TimsClean Trainer on colab2:
  - Family N256: 6L/256d (6.0M) EXACT vt_kit_model.SpectrumCandidateModel (100% ZERO-CODE DROP-IN for BOTH VT0 VT_CFG['NEURAL'] AND Stage 2 neural_scores.py!)
  - Family N384: 6L/384d (12.6M) wider diverse EXACT vt_kit_model.SpectrumCandidateModel (also 100% ZERO-CODE DROP-IN for VT0 & Stage 2!)
  - Family G_LONG: 44-epoch full-cosine 6.69M V4GraphTimsClean (continuing the steeply climbing ep-18 Pure=0.3095 / MW>=650=0.4149 trajectory!)

All hard forensic invariants strictly enforced:
  1. ZERO pool_only hard negatives (strict same-formula-first train_ids-only pools).
  2. ZERO n_peaks / neutral_m meta shortcuts (exact 4-dim [prec/1000, ce/100, ce_known, pol]).
  3. timsTOF weak-peak grass (45%) + CE-masking (20%) + jitter augmentation.
  4. For N256 / N384: exact adduct_v1_id (0..10 matching vt_kit_features.ADDUCTS bit-for-bit!) and exact vt_kit_model.SpectrumCandidateModel state_dict keys!
  5. Live dual-pass holdout GO-GATE: clean val1000 + timsTOF-grass val1000 + |bias_gap_np| <= 0.12.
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


class SpectrumCandidateModel(nn.Module):
    """BIT-FOR-BIT IDENTICAL to vt_kit_model.SpectrumCandidateModel (exact param names & forward!)."""

    def __init__(self, cfg: dict):
        super().__init__()
        d = int(cfg["width"])
        self.cfg = cfg
        self.register_buffer("freq", 2.0 ** torch.arange(10).float())
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, int(cfg["heads"]), d * 4, float(cfg["dropout"]), batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, int(cfg["layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, int(cfg["embedding"]))
        self.fp_head = nn.Linear(d, int(cfg["fp_bits"]))
        self.molecule = nn.Sequential(
            nn.Linear(int(cfg["fp_bits"]), 512),
            nn.GELU(),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(512, int(cfg["embedding"])),
        )

    def encode_spectra(self, x, lengths, meta, adduct):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(fp), dim=-1)


class V45Dataset(v4t.V4Dataset):
    def __init__(self, data_dir: Path, fp_file: str = "mol_fp_v4_taut_r2_packed.npy", max_peaks: int = 96, use_v1_adducts: bool = False):
        super().__init__(data_dir=data_dir, fp_file=fp_file, max_peaks=max_peaks)
        if use_v1_adducts:
            sm = np.load(data_dir / "spec_meta.npz")
            self.adduct_id = sm["adduct_v1_id"].astype(np.int64)
            assert int(self.adduct_id.min()) >= 0 and int(self.adduct_id.max()) <= 10, f"Invalid adduct_v1_id range: {self.adduct_id.min()}..{self.adduct_id.max()}"
            print(f"[v45-data] Switched adduct_id -> exact vt_kit adduct_v1_id (unique={np.unique(self.adduct_id).tolist()})", flush=True)


def get_v45_cfg(family: str, args) -> dict:
    if family == "N256":
        return {
            "seed": 20261145,
            "arch": "SpectrumCandidateModel",
            "family": "N256",
            "fp_file": "mol_fp_v4_taut_r2_packed.npy",
            "fp_bits": 2048,
            "max_peaks": 96,
            "min_peaks": 1,
            "width": 256,
            "heads": 8,
            "layers": 6,
            "embedding": 256,
            "dropout": 0.15,
            "temperature": 0.10,
            "aux_weight": 0.50,
            "fp_score_weight": 2.0,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 16,
            "negative_pool": 128,
            "steps_per_epoch": args.steps_per_epoch or 600,
            "lr": 3.0e-4,
            "weight_decay": 0.025,
            "ema_decay": 0.998,
            "val_every": 5,
            "patience": 7,
            "neg_source": "strict_same_formula_first_train_ids_only",
            "tims_grass_aug": True,
            "vt_native_compat": True,
        }
    if family == "N384":
        return {
            "seed": 20261146,
            "arch": "SpectrumCandidateModel",
            "family": "N384",
            "fp_file": "mol_fp_v4_taut_r2_packed.npy",
            "fp_bits": 2048,
            "max_peaks": 96,
            "min_peaks": 1,
            "width": 384,
            "heads": 8,
            "layers": 6,
            "embedding": 256,
            "dropout": 0.18,
            "temperature": 0.10,
            "aux_weight": 0.50,
            "fp_score_weight": 2.0,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 16,
            "negative_pool": 128,
            "steps_per_epoch": args.steps_per_epoch or 600,
            "lr": 2.5e-4,
            "weight_decay": 0.035,
            "ema_decay": 0.998,
            "val_every": 5,
            "patience": 7,
            "neg_source": "strict_same_formula_first_train_ids_only",
            "tims_grass_aug": True,
            "vt_native_compat": True,
        }
    if family == "G_LONG":
        cfg = v4t.get_cfg("G", args)
        cfg["seed"] = 20261147
        cfg["val_every"] = 2
        cfg["patience"] = 8
        cfg["lr"] = 3.2e-4
        cfg["weight_decay"] = 0.03
        return cfg
    raise ValueError(f"Unknown V4.5 family: {family}")


def build_model(family: str, cfg: dict):
    if family in ("N256", "N384"):
        return SpectrumCandidateModel(cfg)
    if family == "G_LONG":
        return kit.V4GraphTimsClean(cfg)
    raise ValueError(family)


def train_v45_stage(family: str, data: V45Dataset, gstore, cfg: dict, out_dir: Path, device: torch.device, *, refit: bool, epochs: int, deadline: float | None):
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

    model = build_model(family, cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'HOLDOUT'}-V45-{family}"
    print(f"[{tag}] params={n_p/1e6:.2f}M, train_ids={len(train_ids):,}, epochs={epochs}, vt_native={cfg.get('vt_native_compat', False)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.98))
    total_steps = epochs * int(cfg["steps_per_epoch"])
    warmup_steps = min(1500, max(200, int(0.05 * total_steps)))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    B = int(cfg["batch_size"])
    K_hard = int(cfg["hard_negatives"])
    steps_per_ep = int(cfg["steps_per_epoch"])
    edge_drop = float(cfg.get("edge_drop", 0.08))
    ema_decay = float(cfg.get("ema_decay", 0.998))
    patience = int(cfg.get("patience", 7))
    temp = float(cfg["temperature"])

    is_graph = family == "G_LONG"
    ev_fam = "G" if is_graph else "S"
    sub_dir = out_dir / f"v45_{family.lower()}"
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
            sr1 = np.array([rng.choice(data.by_mol[int(m)]) for m in batch_mids], dtype=np.int64)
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

            bx1 = data.make_batch_v4(sr1, device, augment=True, rng=rng)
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
                    z, pt1, pw1, pv1, aux_fp = model.encode_spectra(*bx1)
                    ms = model.maxsim_pair_scores(pt1, pw1, pv1, cand_h, cand_aw, cand_am)
                    logits_pos = (z @ m_pos.T) / temp
                    logits_neg = (torch.einsum("bd,bkd->bk", z, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                    loss_glob = F.cross_entropy(torch.cat([logits_pos, logits_neg], dim=1), torch.arange(B, device=device))
                    cand_glob = torch.einsum("bd,bcd->bc", z, cand_g) / temp
                    loss_rerank = F.cross_entropy((cand_glob + ms).masked_fill(dup_rerank, float("-inf")), torch.zeros(B, dtype=torch.long, device=device))
                    loss_aux = F.binary_cross_entropy_with_logits(aux_fp, pos_fp_target, pos_weight=pos_weight)
                    loss = 0.60 * loss_glob + 0.60 * loss_rerank + float(cfg["aux_weight"]) * loss_aux
            else:
                u_fp = data.get_fp_tensor(uniq_mids, device, bits=fp_bits)
                pos_fp_target = u_fp[pos_u_ix]
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    z, pred_fp = model.encode_spectra(*bx1)
                    u_emb = model.encode_molecules(u_fp)
                    m_pos, m_neg = u_emb[pos_u_ix], u_emb[neg_u_ix]
                    logits_pos = (z @ m_pos.T) / temp
                    logits_neg = (torch.einsum("bd,bkd->bk", z, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                    loss_ret = F.cross_entropy(torch.cat([logits_pos, logits_neg], dim=1), torch.arange(B, device=device))
                    loss_aux = F.binary_cross_entropy_with_logits(pred_fp, pos_fp_target, pos_weight=pos_weight)
                    loss = loss_ret + float(cfg["aux_weight"]) * loss_aux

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
            break
        rec = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "lr": round(float(opt.param_groups[0]["lr"]), 6), "secs": round(time.time() - t_ep, 1)}
        if refit:
            if ep % 10 == 0 or ep == epochs or stopped:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
        else:
            if ep % int(cfg.get("val_every", 5)) == 0 or ep == epochs or stopped:
                ev = v4t.evaluate_v4(ema_model, ev_fam, data, gstore, device, cfg)
                rec.update(ev)
                sel = 0.5 * (ev["mrr25"] + ev["mrr25_tims_grass"])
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
        if (not refit and ("mrr25" in rec or ep <= 3)) or (refit and (ep % 10 == 0 or ep == epochs or ep == 1)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_sel={best_score:.5f}, bad_evals={bad_evals})", flush=True)
            break

    return {"best_epoch": best_ep, "best_sel_mrr25": round(best_score, 5), "best_val_metrics": best_ev, "completed_epochs": len(history), "stopped": stopped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["N256", "N384", "G_LONG"])
    ap.add_argument("--data", type=Path, default=Path("/content/scorer_v2_next_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v45_out"))
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--hard-negatives", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V4.5-{args.family}] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_v45_cfg(args.family, args)
    epochs = args.epochs or (180 if args.family == "N256" else (160 if args.family == "N384" else 44))
    sub_dir = args.out / f"v45_{args.family.lower()}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    # Write BOTH config.json AND config_used.json so vt_runner.py & neural_scores.py load natively!
    (sub_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (sub_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")

    use_v1_adducts = args.family in ("N256", "N384")
    data = V45Dataset(args.data, fp_file=cfg["fp_file"], max_peaks=cfg["max_peaks"], use_v1_adducts=use_v1_adducts)
    if device.type == "cuda":
        data.pin_fps_to_device(device)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz") if args.family == "G_LONG" else None

    holdout_deadline = t0 + args.max_hours * (1.0 if args.no_refit else 0.54) * 3600.0
    h_res = train_v45_stage(args.family, data, gstore, cfg, args.out, device, refit=False, epochs=epochs, deadline=holdout_deadline)
    ev = h_res.get("best_val_metrics") or {}
    bias_ok = abs(float(ev.get("bias_gap_np", 9.9))) <= 0.12 and abs(float(ev.get("bias_gap_np_tims", 9.9))) <= 0.12
    mrr_ok = float(ev.get("mrr25", 0.0)) >= 0.45 and float(ev.get("mrr25_tims_grass", 0.0)) >= 0.44
    go = bias_ok and mrr_ok
    summary = {"family": args.family, "holdout": h_res, "bias_gate_ok": bias_ok, "mrr_gate_ok": mrr_ok, "go_gate_passed": go}
    print(f"[GO-GATE-V45-{args.family}] {json.dumps(summary)}", flush=True)

    if go and (not args.no_refit) and h_res["best_epoch"] > 0:
        refit_deadline = t0 + args.max_hours * 3600.0
        r_res = train_v45_stage(args.family, data, gstore, cfg, args.out, device, refit=True, epochs=h_res["best_epoch"], deadline=refit_deadline)
        summary["refit"] = r_res

    (sub_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V45-{args.family}] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
