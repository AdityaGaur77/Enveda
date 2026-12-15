#!/usr/bin/env python3
"""V7-G_XINST Trainer & Apples-to-Apples TimNP-CV-500 A/B Controller on colab2 (A100).

Innovations over V6-G_PHYS (tested head-to-head on identical zero-leakage TimNP-CV-500!):
  1. Cross-Instrument Invariance Alignment (`L_xinst`): every 128-mol batch includes 16
     strictly-in-train paired (timsTOF, non-timsTOF) molecules (upweighting paired NPs 2:1),
     with sr1=real timsTOF and sr2=real Orbitrap/Q-TOF, pulling z_tims & z_nontims together
     + aligning formula predictions so 65,765 Orbitrap NPs transfer cleanly to timsTOF.
  2. Gradient-Reversal Instrument Discriminator (GRL, training-only, 0 inference overhead):
     blocks z_glob from encoding `is_tims` (preventing the `timsTOF -> synthetic enveda-180`
     spurious shortcut).
  3. NP-Balanced Chemical Sampling (16 paired + 64 NP + 48 synthetic timsTOF per 128 batch)
     instead of letting synthetic enveda-180 drown out NPs 3:1.
  4. Learned Multi-Spectrum Quality-Gated Attention Pooling (`spec_quality_head`):
     learns end-to-end per-spectrum informativeness weights for multi-spectrum molecules
     (matching test.parquet mean 3.0 spectra/mol across mixed +/- modes & CEs).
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
import train_v5_puretims as v5t
import train_v6_gphys as v6t


class V7XInstDataset(v6t.V6PhysDataset):
    """V6PhysDataset + exact 1-to-1 spec_is_tims + TimNP-CV-500 zero-leakage split & paired indices."""

    def __init__(self, data_dir: Path, fp_file: str, max_peaks: int = 96):
        super().__init__(data_dir, fp_file=fp_file, max_peaks=max_peaks)
        t0 = time.time()
        self.spec_is_tims = np.load(data_dir / "spec_is_tims.npy")
        self.spec_is_enp = np.load(data_dir / "spec_is_enp.npy")
        assert len(self.spec_is_tims) == len(self.mol_idx), "spec_is_tims length mismatch!"

        meta = np.load(data_dir / "timnp_cv500_meta.npz")
        self.timnp_val_mids = meta["timnp_val_mids"].astype(np.int32)
        self.cv_train_mask = meta["cv_train_mask"].astype(np.bool_)
        self.cv_train_mids = np.flatnonzero(self.cv_train_mask).astype(np.int32)
        self.paired_cv_mids = meta["paired_train_mids"].astype(np.int32)
        self.paired_all_mids = meta["paired_all_mids"].astype(np.int32)

        vc500 = np.load(data_dir / "val_candidates_timnp500.npz")
        self.timnp_val_cands = {int(k): vc500[k].astype(np.int32) for k in vc500.files}

        # Verify ZERO scaffold overlap between cv_train_mids and BOTH TimNP-CV-500 and val1000
        tr_scafs = set(self.mol.loc[self.cv_train_mids, "scaffold"].values.tolist())
        v500_scafs = set(self.mol.loc[self.timnp_val_mids, "scaffold"].values.tolist())
        v1000_scafs = set(self.mol.loc[self.val_mids, "scaffold"].values.tolist())
        assert len(tr_scafs & v500_scafs) == 0, "FATAL: scaffold overlap with TimNP-CV-500!"
        assert len(tr_scafs & v1000_scafs) == 0, "FATAL: scaffold overlap with val1000!"

        # Build fast per-molecule tims vs non-tims spectrum lists.
        # Note: V4Dataset deduplicates self.by_mol across libraries; build by_mol_tims directly from
        # raw spec_is_tims==1 rows so Orbitrap copies never deduplicate away real timsTOF spectra!
        self.by_mol_tims: dict[int, np.ndarray] = {}
        self.by_mol_nontims: dict[int, np.ndarray] = {}
        tims_rows = np.flatnonzero(self.spec_is_tims == 1)
        t_mids = self.mol_idx[tims_rows]
        t_ord = np.argsort(t_mids, kind="stable")
        t_rows_s = tims_rows[t_ord]
        t_mids_s = t_mids[t_ord]
        u_m, u_idx, u_cnt = np.unique(t_mids_s, return_index=True, return_counts=True)
        for m, st_i, cn in zip(u_m.tolist(), u_idx.tolist(), u_cnt.tolist()):
            self.by_mol_tims[m] = t_rows_s[st_i : st_i + cn]
        for m, arr in self.by_mol.items():
            nt = self.spec_is_tims[arr] == 0
            if nt.any():
                self.by_mol_nontims[m] = arr[nt]

        self.cv_train_mids = np.asarray([m for m in self.cv_train_mids.tolist() if m in self.by_mol], dtype=np.int32)
        self.paired_cv_mids = np.asarray(
            [m for m in self.paired_cv_mids.tolist() if (m in self.by_mol_tims and m in self.by_mol_nontims)],
            dtype=np.int32,
        )
        self.paired_all_mids = np.asarray(
            [m for m in self.paired_all_mids.tolist() if (m in self.by_mol_tims and m in self.by_mol_nontims)],
            dtype=np.int32,
        )
        assert all(int(m) in self.by_mol_tims for m in self.timnp_val_mids), "Missing timsTOF spectra for TimNP-CV-500!"

        self.timnp_is_enp = np.array(
            [bool(np.any(self.spec_is_enp[self.by_mol_tims[int(m)]] == 1)) for m in self.timnp_val_mids],
            dtype=np.bool_,
        )
        print(
            f"[v7-data] Loaded TimNP-CV-500 (N={len(self.timnp_val_mids)}, enp={int(self.timnp_is_enp.sum())}), "
            f"cv_train={len(self.cv_train_mids):,}, paired_cv={len(self.paired_cv_mids):,}, paired_all={len(self.paired_all_mids):,} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )


def sample_structured_batch(
    data: V7XInstDataset,
    train_ids: np.ndarray,
    paired_ids: np.ndarray,
    np_ids: np.ndarray,
    syn_ids: np.ndarray,
    paired_probs: np.ndarray,
    B: int,
    n_pair: int,
    n_np: int,
    rng: np.random.Generator,
):
    """Return (batch_mids[B], sr1[B], sr2[B], is_xinst_mask[B], is_tims1[B], is_tims2[B])."""
    n_pair = min(n_pair, len(paired_ids), B // 2)
    p_mids = rng.choice(paired_ids, size=n_pair, replace=False, p=paired_probs)
    used = set(p_mids.tolist())

    # Draw NP and synthetic molecules without duplicates
    need_np = min(n_np, B - n_pair)
    cand_np = rng.choice(np_ids, size=min(len(np_ids), need_np + n_pair + 16), replace=False)
    sel_np = [int(m) for m in cand_np if int(m) not in used][:need_np]
    used.update(sel_np)

    need_syn = B - len(p_mids) - len(sel_np)
    cand_syn = rng.choice(syn_ids, size=min(len(syn_ids), need_syn + len(used) + 32), replace=False)
    sel_syn = [int(m) for m in cand_syn if int(m) not in used][:need_syn]
    used.update(sel_syn)

    # Fallback pad if ever short
    if len(p_mids) + len(sel_np) + len(sel_syn) < B:
        extra = [int(m) for m in rng.choice(train_ids, size=B, replace=False) if int(m) not in used]
        sel_syn.extend(extra[: B - len(p_mids) - len(sel_np) - len(sel_syn)])

    batch_mids = np.concatenate([p_mids, np.asarray(sel_np, dtype=np.int32), np.asarray(sel_syn, dtype=np.int32)])
    sr1 = np.empty(B, dtype=np.int64)
    sr2 = np.empty(B, dtype=np.int64)
    is_xinst = np.zeros(B, dtype=np.bool_)

    # First n_pair rows: STRICTLY sr1=timsTOF, sr2=non-timsTOF!
    for i in range(n_pair):
        m = int(batch_mids[i])
        at = data.by_mol_tims[m]
        an = data.by_mol_nontims[m]
        sr1[i] = at[int(rng.integers(0, len(at)))]
        sr2[i] = an[int(rng.integers(0, len(an)))]
        is_xinst[i] = True

    # Remaining rows: standard 2-spectrum sampling
    r1, r2, _ = v5t.sample_pair_spectra(data.by_mol, batch_mids[n_pair:], rng)
    sr1[n_pair:] = r1
    sr2[n_pair:] = r2

    t1 = data.spec_is_tims[sr1].astype(np.float32)
    t2 = data.spec_is_tims[sr2].astype(np.float32)
    return batch_mids, sr1, sr2, is_xinst, t1, t2


@torch.inference_mode()
def evaluate_timnp500(model, data: V7XInstDataset, gstore: v4t.GraphInRamStore, device: torch.device, cfg: dict):
    """Evaluate strictly Murcko-held-out TimNP-CV-500 using ONLY real Enveda timsTOF spectra!"""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    temp = float(cfg["temperature"])
    has_q = hasattr(model, "encode_spectra_with_quality")

    mrr_u, t1_u, mrr_a, t1_a = [], [], [], []
    mrr_enp_u, mrr_enp_a, mrr_po_a, z_tr_np, z_po_np = [], [], [], [], []

    for idx_m, mid in enumerate(data.timnp_val_mids):
        im = int(mid)
        sr = data.by_mol_tims[im]  # ONLY real timsTOF spectra!
        ids = data.timnp_val_cands[im]
        gb = gstore.collate_ids(ids, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            g_mol, h_tok, a_w, a_m = model.encode_graphs(gb, edge_drop=0.0)

        sc_list, q_list = [], []
        for st in range(0, len(sr), 32):
            sub = sr[st : st + 32]
            bx = data.make_batch_phys(sub, device, augment=False, rng=None)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                if has_q:
                    z_s, p_tok, p_w, p_v, _, _, q_s = model.encode_spectra_with_quality(*bx)
                else:
                    z_s, p_tok, p_w, p_v, _ = model.encode_spectra(*bx)
                    q_s = torch.zeros(len(sub), device=device, dtype=torch.float32)
            ns = len(sub)
            s_glob = (z_s.float() @ g_mol.float().T) / temp
            s_ms = model.maxsim_pair_scores(
                p_tok, p_w, p_v,
                h_tok.unsqueeze(0).expand(ns, -1, -1, -1),
                a_w.unsqueeze(0).expand(ns, -1, -1),
                a_m.unsqueeze(0).expand(ns, -1, -1),
            )
            sc_list.append((s_glob + s_ms).float().cpu().numpy())
            q_list.append(q_s.float().cpu().numpy())

        sc_mat = np.concatenate(sc_list, axis=0)  # (M, C)
        q_vec = np.concatenate(q_list, axis=0)    # (M,)
        sc_unif = sc_mat.mean(0)
        q_shift = q_vec - q_vec.max()
        w_attn = np.exp(q_shift)
        w_attn = w_attn / max(float(w_attn.sum()), 1e-12)
        sc_attn = (w_attn[:, None] * sc_mat).sum(0)

        rk_u = 1 + int(np.sum(sc_unif[1:] >= sc_unif[0]))
        rk_a = 1 + int(np.sum(sc_attn[1:] >= sc_attn[0]))
        mu = 1.0 / rk_u if rk_u <= 25 else 0.0
        ma = 1.0 / rk_a if rk_a <= 25 else 0.0
        mrr_u.append(mu); t1_u.append(int(rk_u == 1))
        mrr_a.append(ma); t1_a.append(int(rk_a == 1))
        if data.timnp_is_enp[idx_m]:
            mrr_enp_u.append(mu); mrr_enp_a.append(ma)

        zs = (sc_attn - sc_attn.mean()) / max(float(sc_attn.std()), 1e-6)
        dec_ids, dec_sc, dec_zs = ids[1:], sc_attn[1:], zs[1:]
        dec_tr = data.in_train[dec_ids] == 1
        dec_po = data.in_train[dec_ids] == 0
        dec_np = data.is_np[dec_ids] == 1
        if dec_po.sum() >= 5:
            r_po = 1 + int(np.sum(dec_sc[dec_po] >= sc_attn[0]))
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


def get_v7_cfg(args, variant: str) -> dict:
    cfg = v6t.get_v6_cfg(args)
    cfg.update(
        {
            "seed": 20261171 if variant == "v7_xinst" else 20261161,
            "arch": "V7GraphXInst" if variant == "v7_xinst" else "V6GraphPhys",
            "family": "G_XINST" if variant == "v7_xinst" else "G_PHYS_CTRL",
            "variant": variant,
            "xinst_weight": 0.25 if variant == "v7_xinst" else 0.0,
            "xinst_infonce_weight": 0.15 if variant == "v7_xinst" else 0.0,
            "xinst_form_weight": 0.10 if variant == "v7_xinst" else 0.0,
            "grl_weight": 0.08 if variant == "v7_xinst" else 0.0,
            "grl_max_lambda": 0.12 if variant == "v7_xinst" else 0.0,
            "grl_warmup_epochs": 8,
            "batch_n_paired": 16 if variant == "v7_xinst" else 0,
            "batch_n_np": 64 if variant == "v7_xinst" else 0,
            "steps_per_epoch": args.steps_per_epoch or 650,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 16,
            "patience": 6,
        }
    )
    return cfg


def train_stage(
    data: V7XInstDataset,
    gstore: v4t.GraphInRamStore,
    cfg: dict,
    sub_dir: Path,
    device: torch.device,
    *,
    refit: bool,
    epochs: int,
    deadline: float | None,
):
    variant = cfg["variant"]
    is_v7 = variant == "v7_xinst"
    seed = int(cfg["seed"]) + (707 if refit else 0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    train_ids = data.all_tr_mids if refit else data.cv_train_mids
    paired_ids = data.paired_all_mids if refit else data.paired_cv_mids
    assert (data.in_train[train_ids] == 1).all(), "BUG: pool_only in train_ids"

    # Build NP / synthetic / paired sampling arrays
    np_ids = train_ids[data.is_np[train_ids] == 1]
    syn_ids = train_ids[data.is_np[train_ids] == 0]
    p_w = np.where(data.is_np[paired_ids] == 1, 2.5, 1.0).astype(np.float64)
    paired_probs = p_w / p_w.sum()

    pools = v4t.build_same_formula_train_pools(data.mol, train_ids, count=int(cfg["negative_pool"]))

    fp_bits = int(cfg["aux_fp_bits"])
    counts = np.zeros(fp_bits, dtype=np.float64)
    for st in range(0, len(train_ids), 8192):
        sub = train_ids[st : st + 8192]
        counts += np.unpackbits(data.fp_packed[sub], axis=-1)[..., :fp_bits].sum(0)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = (kit7.V7GraphXInst(cfg) if is_v7 else kit6.V6GraphPhys(cfg)).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'CV'}-{variant.upper()}"
    print(
        f"[{tag}] params={n_p/1e6:.2f}M, train_ids={len(train_ids):,} (np={len(np_ids):,}, syn={len(syn_ids):,}, paired={len(paired_ids):,}), epochs={epochs}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.98))
    total_steps = epochs * int(cfg["steps_per_epoch"])
    warmup_steps = min(1500, max(100, int(0.05 * total_steps)))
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
    patience = int(cfg.get("patience", 6))
    temp = float(cfg["temperature"])
    align_w = float(cfg.get("align_weight", 0.12))
    aux_w = float(cfg.get("aux_weight", 0.50))
    form_w = float(cfg.get("formula_weight", 0.25))
    xinst_w = float(cfg.get("xinst_weight", 0.0))
    xinst_nce_w = float(cfg.get("xinst_infonce_weight", 0.0))
    xinst_fw = float(cfg.get("xinst_form_weight", 0.0))
    grl_w = float(cfg.get("grl_weight", 0.0))
    grl_max = float(cfg.get("grl_max_lambda", 0.12))
    grl_warm_ep = max(1, int(cfg.get("grl_warmup_epochs", 8)))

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
    n_tr = len(train_ids)
    labels_b = torch.arange(B, device=device)
    zeros_b = torch.zeros(B, dtype=torch.long, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        losses, x_losses, g_losses = [], [], []
        grl_lam = grl_max * min(1.0, ep / float(grl_warm_ep))

        for step in range(steps_per_ep):
            if deadline is not None and time.monotonic() > deadline:
                stopped = True
                break
            if is_v7:
                batch_mids, sr1, sr2, is_xinst, t1_np, t2_np = sample_structured_batch(
                    data, train_ids, paired_ids, np_ids, syn_ids, paired_probs,
                    B, int(cfg["batch_n_paired"]), int(cfg["batch_n_np"]), rng,
                )
            else:
                pick = rng.choice(n_tr, size=B, replace=False)
                batch_mids = train_ids[pick]
                sr1, sr2, _ = v5t.sample_pair_spectra(data.by_mol, batch_mids, rng)
                is_xinst = np.zeros(B, dtype=np.bool_)
                t1_np = data.spec_is_tims[sr1].astype(np.float32)
                t2_np = data.spec_is_tims[sr2].astype(np.float32)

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

                if is_v7:
                    z1, pt1, pw1, pv1, aux1, f1, q1 = model.encode_spectra_with_quality(*bx1)
                    z2, pt2, pw2, pv2, aux2, f2, q2 = model.encode_spectra_with_quality(*bx2)
                    w12 = F.softmax(torch.stack([q1, q2], dim=-1), dim=-1)
                    w1, w2 = w12[:, 0:1], w12[:, 1:2]
                    z_fused = F.normalize(w1 * z1 + w2 * z2, dim=-1)
                else:
                    z1, pt1, pw1, pv1, aux1 = model.encode_spectra(*bx1)
                    f1 = model._last_formula_pred
                    z2, pt2, pw2, pv2, aux2 = model.encode_spectra(*bx2)
                    f2 = model._last_formula_pred
                    w1 = w2 = 0.5
                    z_fused = F.normalize(0.5 * (z1 + z2), dim=-1)

                def _ret_loss(zq):
                    lp = (zq @ m_pos.T) / temp
                    ln = (torch.einsum("bd,bkd->bk", zq, m_neg) / temp).masked_fill(dup_t, float("-inf"))
                    return F.cross_entropy(torch.cat([lp, ln], dim=1), labels_b)

                loss_glob = 0.35 * _ret_loss(z1) + 0.35 * _ret_loss(z2) + 0.30 * _ret_loss(z_fused)

                ms1 = model.maxsim_pair_scores(pt1, pw1, pv1, cand_h, cand_aw, cand_am)
                ms2 = model.maxsim_pair_scores(pt2, pw2, pv2, cand_h, cand_aw, cand_am)
                cg1 = torch.einsum("bd,bcd->bc", z1, cand_g) / temp
                cg2 = torch.einsum("bd,bcd->bc", z2, cand_g) / temp
                s1 = cg1 + ms1
                s2 = cg2 + ms2
                s_fused = (w1 * s1 + w2 * s2) if is_v7 else 0.5 * (s1 + s2)
                loss_rerank = (
                    0.35 * F.cross_entropy(s1.masked_fill(dup_rerank, float("-inf")), zeros_b)
                    + 0.35 * F.cross_entropy(s2.masked_fill(dup_rerank, float("-inf")), zeros_b)
                    + 0.30 * F.cross_entropy(s_fused.masked_fill(dup_rerank, float("-inf")), zeros_b)
                )

                sim_12 = (z1 @ z2.T) / 0.10
                loss_align = 0.5 * (F.cross_entropy(sim_12, labels_b) + F.cross_entropy(sim_12.T, labels_b))
                loss_aux = F.binary_cross_entropy_with_logits(0.5 * (aux1 + aux2), pos_fp_target, pos_weight=pos_weight)

                if pos_form_val.any():
                    loss_form = F.smooth_l1_loss((0.5 * (f1 + f2))[pos_form_val], pos_form_tgt[pos_form_val], beta=0.2)
                else:
                    loss_form = loss_glob.new_zeros(())

                loss_xinst = loss_glob.new_zeros(())
                loss_grl = loss_glob.new_zeros(())
                if is_v7:
                    n_xi = int(is_xinst.sum())
                    if n_xi >= 2:
                        zt, zn = z1[:n_xi], z2[:n_xi]
                        cos_loss = (1.0 - (zt * zn).sum(-1)).mean()
                        lbl_xi = torch.arange(n_xi, device=device)
                        sim_xi = (zt @ zn.T) / 0.10
                        nce_xi = 0.5 * (F.cross_entropy(sim_xi, lbl_xi) + F.cross_entropy(sim_xi.T, lbl_xi))
                        form_xi = F.smooth_l1_loss(f1[:n_xi], f2[:n_xi], beta=0.2)
                        loss_xinst = xinst_w * cos_loss + xinst_nce_w * nce_xi + xinst_fw * form_xi
                    if grl_w > 0.0:
                        t_tgt = torch.from_numpy(np.concatenate([t1_np, t2_np])).to(device, non_blocking=True)
                        z_cat = torch.cat([z1, z2], dim=0)
                        inst_logits = model.predict_instrument_grl(z_cat, grl_lam)
                        loss_grl = grl_w * F.binary_cross_entropy_with_logits(inst_logits, t_tgt)

                loss = (
                    0.60 * loss_glob
                    + 0.60 * loss_rerank
                    + align_w * loss_align
                    + aux_w * loss_aux
                    + form_w * loss_form
                    + loss_xinst
                    + loss_grl
                )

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
            g_losses.append(float(loss_grl.detach()))

        if not losses:
            if refit and not final_path.is_file():
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep - 1, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

        rec = {
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 4),
            "xinst_loss": round(float(np.mean(x_losses)), 4),
            "grl_loss": round(float(np.mean(g_losses)), 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "secs": round(time.time() - t_ep, 1),
        }
        if refit:
            if ep % 5 == 0 or ep == epochs or stopped:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
        else:
            if ep % int(cfg.get("val_every", 2)) == 0 or ep == epochs or stopped:
                ev500 = evaluate_timnp500(ema_model, data, gstore, device, cfg)
                ev1000 = v4t.evaluate_v4(ema_model, "G", data, gstore, device, cfg)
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
        if (not refit and ("timnp_mrr25_attn" in rec or ep <= 2)) or (refit and (ep % 5 == 0 or ep == epochs or ep == 1 or stopped)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_sel={best_sel:.5f}, bad_evals={bad_evals})", flush=True)
            if refit:
                v4t.save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, final_path)
            break

    return {
        "variant": variant,
        "best_epoch": best_ep,
        "best_sel_score": round(best_sel, 5),
        "best_val_metrics": best_ev,
        "completed_epochs": len(history),
        "stopped": stopped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/content/scorer_v2_next_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v7_out"))
    ap.add_argument("--mode", choices=["ab_then_refit", "v7_only", "ctrl_only"], default="ab_then_refit")
    ap.add_argument("--ctrl-epochs", type=int, default=24)
    ap.add_argument("--v7-epochs", type=int, default=34)
    ap.add_argument("--refit-epochs", type=int, default=38)
    ap.add_argument("--steps-per-epoch", type=int, default=650)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hard-negatives", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=4.5)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7-XINST] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = V7XInstDataset(args.data, fp_file="mol_fp_v4_taut_r2_packed.npy", max_peaks=96)
    if device.type == "cuda":
        data.pin_fps_to_device(device)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz")

    summary = {"mode": args.mode}
    ctrl_timnp = 0.0

    if args.mode in ("ab_then_refit", "ctrl_only"):
        cfg_c = get_v7_cfg(args, "ctrl_v6")
        c_dir = args.out / "v6_ctrl_timnp"
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "config.json").write_text(json.dumps(cfg_c, indent=2) + "\n")
        c_res = train_stage(data, gstore, cfg_c, c_dir, device, refit=False, epochs=args.ctrl_epochs, deadline=t0 + args.max_hours * 0.30 * 3600.0)
        summary["ctrl_v6"] = c_res
        ctrl_timnp = float((c_res.get("best_val_metrics") or {}).get("timnp_mrr25_unif", 0.0))

    if args.mode in ("ab_then_refit", "v7_only"):
        cfg_v7 = get_v7_cfg(args, "v7_xinst")
        v_dir = args.out / "v7_g_xinst"
        v_dir.mkdir(parents=True, exist_ok=True)
        (v_dir / "config.json").write_text(json.dumps(cfg_v7, indent=2) + "\n")
        (v_dir / "config_used.json").write_text(json.dumps(cfg_v7, indent=2) + "\n")
        v_res = train_stage(data, gstore, cfg_v7, v_dir, device, refit=False, epochs=args.v7_epochs, deadline=t0 + args.max_hours * 0.65 * 3600.0)
        summary["v7_xinst_cv"] = v_res

        ev7 = v_res.get("best_val_metrics") or {}
        v7_timnp = float(ev7.get("timnp_mrr25_attn", 0.0))
        v7_bias = abs(float(ev7.get("timnp_bias_gap_np", 9.9)))
        delta_timnp = v7_timnp - ctrl_timnp
        go = (v7_timnp >= ctrl_timnp + 0.005) and (v7_bias <= 0.15) and (v7_timnp >= 0.45)
        summary["go_gate"] = {
            "ctrl_timnp_mrr25": round(ctrl_timnp, 5),
            "v7_timnp_mrr25": round(v7_timnp, 5),
            "delta_timnp": round(delta_timnp, 5),
            "v7_bias_gap_np": round(v7_bias, 4),
            "passed": go,
        }
        print(f"[GO-GATE-V7-G_XINST] {json.dumps(summary['go_gate'])}", flush=True)

        if go and args.mode == "ab_then_refit":
            refit_ep = min(40, max(28, int(v_res["best_epoch"]) + 4))
            r_res = train_stage(data, gstore, cfg_v7, v_dir, device, refit=True, epochs=refit_ep, deadline=t0 + args.max_hours * 3600.0)
            summary["v7_xinst_refit"] = r_res
            summary["refit_target_epochs"] = refit_ep

    (args.out / "v7_ab_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V7-XINST] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
