#!/usr/bin/env python3
"""V7-CrossPhys Trainer: Physics-Biased Bidirectional Peak<->Atom Cross-Attention Top-25 Isomer Reranker.

Trains the lightweight (~0.65M param, ~1.3 MB fp16) V7CrossPhysHead on top of frozen V7-G_XINST
(`h_peaks`, `h_atoms`, `formula_head`) + exact MAGMa v2 Peak<->Atom Bond-Cleavage Physics Tensor.

Hard-negative mining:
  1. Encodes all 715k pool molecules ONCE with frozen V7-G_XINST (`g_glob`) in ~15s on L4 GPU.
  2. For curated NP + cross-instrument paired + diverse timsTOF training molecules (strictly ZERO
     Murcko-scaffold overlap with TimNP-CV-500 & val1000 in CV mode!), mines the Top-16 hardest
     same-formula / ±10ppm isomers by `g_glob` cosine similarity (so 100% of training capacity
     focuses on bi-encoder-confusable constitutional isomers!).
  3. Pre-enumerates compact MAGMa v2 fragments (with atom bitmasks) in parallel across CPU cores
     ONLY for the unique molecules in the mined training + TimNP-CV-500 Top-25 sets (~30-45s).
  4. Trains V7CrossPhysHead via listwise CE + pairwise hard-negative margin + small residual L2,
     gating live every epoch on TimNP-CV-500 (500 real timsTOF NPs, 206 enveda-np-examples)
     strictly head-to-head against BOTH `V7-G` alone AND `V7-G + Pure MAGMa v2`!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magma_v2_kit as mk
import train_v4_timsclean as v4t
import train_v7_g_xinst as v7t
import v6_phys_kit as kit6
import v7_crossphys_kit as kitc
import v7_xinst_kit as kit7

ADDUCTS_LIST = ["UNK"] + list(kit6.ADDUCTS_V4)


def _worker_enum_masks(args):
    cid, smi = args
    return cid, mk.enumerate_cleavage_v2(smi, max_ring_bonds=32, max_frags_out=192, return_masks=True)


def extract_cand_phys_vec(
    base_glob: float,
    base_ms: float,
    mag_cal: float,
    mag_raw: float,
    mag_cov1: float,
    mag_fexp: float,
    form_l1: float,
    frag_info: dict | None,
    prec_mz: float,
) -> np.ndarray:
    na = float(frag_info["n_atoms"]) if frag_info is not None else 1.0
    nr = float(frag_info["n_rings"]) if frag_info is not None else 0.0
    nf = float(len(frag_info["mass"])) if frag_info is not None else 0.0
    dens = nf / max(prec_mz - 55.0, 100.0)
    return np.array(
        [
            base_glob / 10.0,
            base_ms / 10.0,
            mag_cal,
            mag_raw,
            mag_cov1,
            mag_fexp,
            min(form_l1, 5.0) / 5.0,
            math.log1p(na) / 4.5,
            math.log1p(nr) / 2.5,
            math.log1p(dens),
        ],
        dtype=np.float32,
    )


@torch.inference_mode()
def encode_all_pool_glob(v7_model, gstore: v4t.GraphInRamStore, device: torch.device, n_mols: int) -> np.ndarray:
    t0 = time.time()
    emb_dim = int(v7_model.spec_glob.out_features)
    out = np.zeros((n_mols, emb_dim), dtype=np.float16)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bs = 2048 if device.type == "cuda" else 512
    for st in range(0, n_mols, bs):
        en = min(n_mols, st + bs)
        ids = np.arange(st, en, dtype=np.int64)
        gb = gstore.collate_ids(ids, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            g_mol, _, _, _ = v7_model.encode_graphs(gb, edge_drop=0.0)
        out[st:en] = g_mol.float().cpu().numpy().astype(np.float16)
    print(f"[mine] Encoded {n_mols:,} pool graphs g_glob in {time.time()-t0:.1f}s", flush=True)
    return out


def mine_hard_isomer_pools(
    query_mids: np.ndarray,
    mol_formula: np.ndarray,
    mol_mass: np.ndarray,
    g_glob_fp16: np.ndarray,
    in_train: np.ndarray,
    top_k: int = 16,
) -> dict[int, np.ndarray]:
    """For each query mol, find Top-K hardest same-formula (or ±10ppm fallback) isomers by g_glob cosine."""
    t0 = time.time()
    by_form: dict[str, list[int]] = defaultdict(list)
    for idx, f in enumerate(mol_formula):
        if f:
            by_form[str(f)].append(idx)
    by_form_arr = {k: np.asarray(v, dtype=np.int32) for k, v in by_form.items()}

    mass_order = np.argsort(mol_mass)
    mass_sorted = mol_mass[mass_order]

    pools: dict[int, np.ndarray] = {}
    same_f_cnt = 0
    for m in query_mids:
        im = int(m)
        f = str(mol_formula[im])
        cands = by_form_arr.get(f, np.empty(0, dtype=np.int32))
        cands = cands[cands != im]
        if len(cands) < top_k:
            mm = float(mol_mass[im])
            tol = max(0.005, mm * 15e-6)
            lo = int(np.searchsorted(mass_sorted, mm - tol, side="left"))
            hi = int(np.searchsorted(mass_sorted, mm + tol, side="right"))
            extra = mass_order[lo:hi]
            extra = extra[extra != im]
            if len(cands) > 0:
                cands = np.unique(np.concatenate([cands, extra]))
            else:
                cands = extra
        if len(cands) < 3:
            continue
        if len(cands) > top_k:
            # Cap giant formula buckets before matmul for speed
            if len(cands) > 2048:
                # Deterministic stride slice including both in_train & pool_only
                step = max(1, len(cands) // 2048)
                cands = cands[::step]
            qv = g_glob_fp16[im].astype(np.float32)
            cv = g_glob_fp16[cands].astype(np.float32)
            sims = cv @ qv
            # Pick hardest top_k (mix of hardest overall + hardest pool-only to keep bias low!)
            ord_s = np.argsort(-sims)
            sel = cands[ord_s[:top_k]]
        else:
            sel = cands
        pools[im] = sel.astype(np.int32)
        if np.any(mol_formula[sel] == f):
            same_f_cnt += 1
    print(
        f"[mine] Mined hard Top-{top_k} isomer pools for {len(pools):,}/{len(query_mids):,} queries "
        f"(same-formula hit={same_f_cnt:,}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return pools


class CrossPhysTrainDataset(Dataset):
    """Samples (1 spectrum of query mol, K=8 candidates [1 true + 7 hard isomers]) + exact MAGMa v2 Peak<->Atom features."""

    def __init__(
        self,
        query_mids: np.ndarray,
        hard_pools: dict[int, np.ndarray],
        data: v7t.V7XInstDataset,
        frag_map: dict[int, dict],
        k_cands: int = 8,
        max_peaks_cross: int = 48,
        ppm_sigma: float = 7.0,
        seed: int = 20261201,
    ):
        self.query_mids = np.asarray([int(m) for m in query_mids if int(m) in hard_pools], dtype=np.int64)
        self.hard_pools = hard_pools
        self.data = data
        self.frag_map = frag_map
        self.k_cands = k_cands
        self.max_peaks_cross = max_peaks_cross
        self.ppm_sigma = ppm_sigma
        self.epoch = 0
        self.base_seed = seed
        self.paired_set = set(data.paired_all_mids.tolist())

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self) -> int:
        return len(self.query_mids)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx)
        im = int(self.query_mids[idx])

        # Choose one spectrum (if paired, 65% timsTOF / 35% non-timsTOF for cross-instrument robustness!)
        if im in self.paired_set and len(self.data.by_mol_tims.get(im, ())) > 0 and len(self.data.by_mol_nontims.get(im, ())) > 0:
            arr_s = self.data.by_mol_tims[im] if rng.random() < 0.65 else self.data.by_mol_nontims[im]
        else:
            arr_s = self.data.by_mol[im]
        sid = int(arr_s[int(rng.integers(0, len(arr_s)))])

        # Choose K-1 hard negatives from mined pool
        pool = self.hard_pools[im]
        n_neg = self.k_cands - 1
        if len(pool) >= n_neg:
            # Always include top-2 hardest + random sample from rest of top-16
            top_fix = pool[: min(2, len(pool))]
            rem = pool[min(2, len(pool)) :]
            if len(rem) >= n_neg - len(top_fix):
                pick_rem = rng.choice(rem, size=n_neg - len(top_fix), replace=False)
                negs = np.concatenate([top_fix, pick_rem])
            else:
                negs = rng.choice(pool, size=n_neg, replace=False)
        else:
            negs = rng.choice(pool, size=n_neg, replace=True)

        cids = np.empty(self.k_cands, dtype=np.int64)
        cids[0] = im
        cids[1:] = negs

        # Extract spectrum peaks (keep top max_peaks_cross peaks by intensity, sorted by m/z!)
        sa, sb = int(self.data.spec_ptr[sid]), int(self.data.spec_ptr[sid + 1])
        mzs = self.data.peak_mz[sa:sb].astype(np.float64).copy()
        its = self.data.peak_int[sa:sb].astype(np.float64).copy()
        prec = float(self.data.prec_mz[sid])
        pol = int(self.data.pol[sid])
        aid = int(self.data.adduct_id[sid])
        ad_str = ADDUCTS_LIST[aid] if aid < len(ADDUCTS_LIST) else "[M+H]+"

        # Mild realistic mass & intensity augmentation during training (1.5 ppm jitter + exp(0.08*N) intensity)
        if len(mzs) > 0:
            its = np.clip(its * np.exp(rng.normal(0.0, 0.08, size=len(its))), 1e-4, 1.0)
            its = its / max(float(its.max()), 1e-6)
            mzs = mzs * (1.0 + rng.normal(0.0, 1.5e-6, size=len(mzs)))
        if len(mzs) > self.max_peaks_cross:
            top = np.argsort(-its)[: self.max_peaks_cross]
            top.sort()
            mzs, its = mzs[top], its[top]

        L = len(mzs)
        P = self.max_peaks_cross
        # Build exact V6/V7 4-col peak tensor [mz/1000, sqrt(int), log1p(100*int)/log1p(100), max(0,prec-mz)/1000]
        x_spec = np.zeros((P, 4), dtype=np.float32)
        if L > 0:
            x_spec[:L, 0] = (mzs / 1000.0).astype(np.float32)
            x_spec[:L, 1] = np.sqrt(np.clip(its, 0.0, 1.0)).astype(np.float32)
            x_spec[:L, 2] = (np.log1p(100.0 * np.clip(its, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
            x_spec[:L, 3] = (np.maximum(0.0, prec - mzs) / 1000.0).astype(np.float32)

        meta = np.array(
            [
                prec / 1000.0,
                float(np.clip(self.data.ce_ev[sid], 0.0, 500.0)) / 100.0,
                float(self.data.ce_known[sid]),
                float(pol),
            ],
            dtype=np.float32,
        )

        # Build exact MAGMa v2 Peak<->Atom features for each of the K candidates!
        # Find max atoms across these K candidates
        max_a = max(1, max(int(self.frag_map[int(c)]["n_atoms"]) if self.frag_map.get(int(c)) is not None else 1 for c in cids))
        pair_feats = np.zeros((self.k_cands, P, max_a, 6), dtype=np.float32)
        peak_phys = np.zeros((self.k_cands, P, 4), dtype=np.float32)
        mag_scalars = np.zeros((self.k_cands, 4), dtype=np.float32)  # cal, raw, cov1, fexp
        cand_meta = np.zeros((self.k_cands, 3), dtype=np.float32)    # n_atoms, n_rings, density

        pm_pad = np.zeros(P, dtype=np.float64)
        if L > 0:
            pm_pad[:L] = mzs
        for ci, c in enumerate(cids):
            finfo = self.frag_map.get(int(c))
            na = int(finfo["n_atoms"]) if finfo is not None else 1
            cal, raw, cov1, fexp = mk.score_spectrum_magma_v2(mzs, its, prec, pol, ad_str, finfo, ppm_sigma=self.ppm_sigma)
            mag_scalars[ci] = [cal, raw, cov1, fexp]
            nf = float(len(finfo["mass"])) if finfo is not None else 0.0
            nr = float(finfo["n_rings"]) if finfo is not None else 0.0
            cand_meta[ci] = [math.log1p(na) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
            if L > 0 and finfo is not None and na > 0:
                pf, pp = mk.build_peak_atom_cleavage_features(mzs, prec, pol, ad_str, finfo, na, ppm_sigma=self.ppm_sigma)
                pair_feats[ci, :L, :na, :] = pf
                peak_phys[ci, :L, :] = pp

        return {
            "x_spec": x_spec,
            "length": L,
            "meta": meta,
            "adduct": aid,
            "cids": cids,
            "pair_feats": pair_feats,
            "peak_phys": peak_phys,
            "mag_scalars": mag_scalars,
            "cand_meta": cand_meta,
            "max_a": max_a,
        }


def collate_cross_batch(items: list[dict]) -> dict:
    B = len(items)
    K = items[0]["cids"].shape[0]
    P = items[0]["x_spec"].shape[0]
    max_a = max(it["max_a"] for it in items)

    x_spec = torch.from_numpy(np.stack([it["x_spec"] for it in items], axis=0))
    lengths = torch.tensor([it["length"] for it in items], dtype=torch.long)
    meta = torch.from_numpy(np.stack([it["meta"] for it in items], axis=0))
    adduct = torch.tensor([it["adduct"] for it in items], dtype=torch.long)
    cids = np.stack([it["cids"] for it in items], axis=0)  # (B, K)

    pair_feats = torch.zeros((B, K, P, max_a, 6), dtype=torch.float32)
    peak_phys = torch.from_numpy(np.stack([it["peak_phys"] for it in items], axis=0))
    mag_scalars = torch.from_numpy(np.stack([it["mag_scalars"] for it in items], axis=0))
    cand_meta = torch.from_numpy(np.stack([it["cand_meta"] for it in items], axis=0))
    for i, it in enumerate(items):
        ma = it["max_a"]
        pair_feats[i, :, :, :ma, :] = torch.from_numpy(it["pair_feats"])

    return {
        "x_spec": x_spec,
        "lengths": lengths,
        "meta": meta,
        "adduct": adduct,
        "cids": cids,
        "pair_feats": pair_feats,
        "peak_phys": peak_phys,
        "mag_scalars": mag_scalars,
        "cand_meta": cand_meta,
    }


def forward_cross_batch(
    v7_model,
    cross_head: kitc.V7CrossPhysHead,
    batch: dict,
    gstore: v4t.GraphInRamStore,
    form_targets: np.ndarray,
    device: torch.device,
    temp: float,
):
    B, K = batch["cids"].shape
    P = batch["x_spec"].shape[1]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    x_s = batch["x_spec"].to(device, non_blocking=True)
    lens = batch["lengths"].to(device, non_blocking=True)
    meta = batch["meta"].to(device, non_blocking=True)
    add = batch["adduct"].to(device, non_blocking=True)

    flat_cids = batch["cids"].reshape(-1)
    gb = gstore.collate_ids(flat_cids, device)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            h_peaks, p_valid, z_glob, p_tok, p_w, form_pred, _ = kitc.extract_v7g_tokens(v7_model, x_s, lens, meta, add)
            h_atoms, a_valid, g_glob, a_tok, a_w = kitc.extract_v7g_graph_tokens(v7_model, gb)

        # Reshape candidate graph outputs to (B, K, ...)
        A_g = h_atoms.shape[1]
        g_glob_bk = g_glob.float().view(B, K, -1)
        a_tok_bk = a_tok.float().view(B, K, A_g, -1)
        a_w_bk = a_w.float().view(B, K, A_g)
        a_val_bk = a_valid.view(B, K, A_g)

        s_glob = torch.einsum("bd,bkd->bk", z_glob.float(), g_glob_bk) / temp
        s_ms = v7_model.maxsim_pair_scores(p_tok, p_w, p_valid, a_tok_bk, a_w_bk, a_val_bk)
        base_score = (s_glob + s_ms).reshape(B * K)

        # Exact formula L1 error using V7-G's 11-dim formula_head
        ft_c = torch.from_numpy(form_targets[flat_cids]).to(device, dtype=torch.float32).view(B, K, -1)
        form_l1 = (form_pred.float().unsqueeze(1) - ft_c).abs().mean(dim=-1)  # (B, K)

    # Align atom dimension A between graph collator and MAGMa pair_feats
    pf_in = batch["pair_feats"].to(device, non_blocking=True)
    A_m = pf_in.shape[3]
    if A_m > A_g:
        pf_in = pf_in[:, :, :, :A_g, :]
    elif A_m < A_g:
        pad = pf_in.new_zeros((B, K, P, A_g - A_m, 6))
        pf_in = torch.cat([pf_in, pad], dim=3)

    pp_in = batch["peak_phys"].to(device, non_blocking=True).reshape(B * K, P, 4)
    ms_in = batch["mag_scalars"].to(device, non_blocking=True)  # (B, K, 4)
    cm_in = batch["cand_meta"].to(device, non_blocking=True)    # (B, K, 3)

    cand_phys = torch.cat(
        [
            ms_in,
            (form_l1.clamp_max(5.0) / 5.0).unsqueeze(-1),
            cm_in,
        ],
        dim=-1,
    ).reshape(B * K, 8)

    hp_rep = h_peaks.float().unsqueeze(1).expand(B, K, P, -1).reshape(B * K, P, -1)
    pv_rep = p_valid.unsqueeze(1).expand(B, K, P).reshape(B * K, P)
    ha_flat = h_atoms.float()
    av_flat = a_valid
    pf_flat = pf_in.reshape(B * K, P, A_g, 6)
    mag_cal = ms_in[:, :, 0].reshape(B * K)

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        cross_score, delta = cross_head(hp_rep, pv_rep, ha_flat, av_flat, pf_flat, pp_in, cand_phys, mag_cal)

    return cross_score.float().view(B, K), delta.float().view(B, K), base_score.float().view(B, K), mag_cal.float().view(B, K)


@torch.inference_mode()
def evaluate_timnp_top25(
    v7_model,
    cross_head: kitc.V7CrossPhysHead,
    val_mids: np.ndarray,
    val_is_enp: np.ndarray,
    top25_cids: np.ndarray,
    ranks_v7: np.ndarray,
    q_weights,
    data: v7t.V7XInstDataset,
    gstore: v4t.GraphInRamStore,
    frag_map: dict[int, dict],
    device: torch.device,
    temp: float,
    max_peaks_cross: int = 48,
    ppm_sigma: float = 7.0,
) -> dict:
    cross_head.eval()
    v7_model.eval()
    mrr_all = t1_all = mrr_enp = sw = sl = mrr_pure = 0.0
    mrr_mag = mrr_enp_mag = 0.0

    for idx_m, mid in enumerate(val_mids):
        im = int(mid)
        cids = top25_cids[idx_m]  # (25,)
        K = len(cids)
        sids = data.by_mol_tims[im]
        wq = q_weights[idx_m]

        # Precompute graph tokens for the 25 candidates ONCE per molecule
        gb = gstore.collate_ids(cids, device)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            h_atoms, a_valid, g_glob, a_tok, a_w = kitc.extract_v7g_graph_tokens(v7_model, gb)
        A_g = h_atoms.shape[1]
        ft_c = torch.from_numpy(data.formula_tgt[cids]).to(device, dtype=torch.float32)  # (K, 11)

        sc_cross_tot = np.zeros(K, dtype=np.float64)
        sc_base_tot = np.zeros(K, dtype=np.float64)
        sc_mag_tot = np.zeros(K, dtype=np.float64)

        for k_s, sid in enumerate(sids):
            sa, sb = int(data.spec_ptr[sid]), int(data.spec_ptr[sid + 1])
            mzs = data.peak_mz[sa:sb].astype(np.float64)
            its = data.peak_int[sa:sb].astype(np.float64)
            prec = float(data.prec_mz[sid])
            pol = int(data.pol[sid])
            aid = int(data.adduct_id[sid])
            ad_str = ADDUCTS_LIST[aid] if aid < len(ADDUCTS_LIST) else "[M+H]+"
            if len(mzs) > max_peaks_cross:
                top = np.argsort(-its)[:max_peaks_cross]
                top.sort()
                mzs, its = mzs[top], its[top]
            L = len(mzs)
            P = max_peaks_cross
            x_s = np.zeros((1, P, 4), dtype=np.float32)
            if L > 0:
                x_s[0, :L, 0] = (mzs / 1000.0).astype(np.float32)
                x_s[0, :L, 1] = np.sqrt(np.clip(its, 0.0, 1.0)).astype(np.float32)
                x_s[0, :L, 2] = (np.log1p(100.0 * np.clip(its, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                x_s[0, :L, 3] = (np.maximum(0.0, prec - mzs) / 1000.0).astype(np.float32)
            meta = np.array([[prec / 1000.0, float(np.clip(data.ce_ev[sid], 0.0, 500.0)) / 100.0, float(data.ce_known[sid]), float(pol)]], dtype=np.float32)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                h_peaks, p_valid, z_glob, p_tok, p_w, form_pred, _ = kitc.extract_v7g_tokens(
                    v7_model,
                    torch.from_numpy(x_s).to(device),
                    torch.tensor([L], dtype=torch.long, device=device),
                    torch.from_numpy(meta).to(device),
                    torch.tensor([aid], dtype=torch.long, device=device),
                )
            s_glob = (z_glob.float() @ g_glob.float().T).squeeze(0) / temp  # (K,)
            s_ms = v7_model.maxsim_pair_scores(
                p_tok, p_w, p_valid,
                a_tok.float().unsqueeze(0), a_w.float().unsqueeze(0), a_valid.unsqueeze(0),
            ).squeeze(0)
            base_s = s_glob + s_ms
            form_l1 = (form_pred.float() - ft_c).abs().mean(dim=-1)

            pf_np = np.zeros((K, P, A_g, 6), dtype=np.float32)
            pp_np = np.zeros((K, P, 4), dtype=np.float32)
            ms_np = np.zeros((K, 4), dtype=np.float32)
            cm_np = np.zeros((K, 3), dtype=np.float32)
            for ci, c in enumerate(cids):
                finfo = frag_map.get(int(c))
                na = min(A_g, int(finfo["n_atoms"])) if finfo is not None else 0
                cal, raw, cov1, fexp = mk.score_spectrum_magma_v2(mzs, its, prec, pol, ad_str, finfo, ppm_sigma=ppm_sigma)
                ms_np[ci] = [cal, raw, cov1, fexp]
                nf = float(len(finfo["mass"])) if finfo is not None else 0.0
                nr = float(finfo["n_rings"]) if finfo is not None else 0.0
                cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                if L > 0 and na > 0:
                    pf, pp = mk.build_peak_atom_cleavage_features(mzs, prec, pol, ad_str, finfo, int(finfo["n_atoms"]), ppm_sigma=ppm_sigma)
                    pf_np[ci, :L, :na, :] = pf[:, :na, :]
                    pp_np[ci, :L, :] = pp

            ms_t = torch.from_numpy(ms_np).to(device)
            cm_t = torch.from_numpy(cm_np).to(device)
            cand_phys = torch.cat(
                [
                    ms_t,
                    (form_l1.clamp_max(5.0) / 5.0).unsqueeze(-1),
                    cm_t,
                ],
                dim=-1,
            )
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                cs, _ = cross_head(
                    h_peaks.float().expand(K, -1, -1),
                    p_valid.expand(K, -1),
                    h_atoms.float(),
                    a_valid,
                    torch.from_numpy(pf_np).to(device),
                    torch.from_numpy(pp_np).to(device),
                    cand_phys,
                    ms_t[:, 0],
                )
            bs_np = base_s.float().cpu().numpy()
            sc_cross_tot += float(wq[k_s]) * cs.float().cpu().numpy()
            sc_base_tot += float(wq[k_s]) * bs_np
            sc_mag_tot += float(wq[k_s]) * (bs_np + 1.4 * ms_np[:, 0])

        # Evaluate BOTH Pure Standalone CrossPhys AND Blended (V7-G + 0.35 * CrossPhys)
        sc_blend = sc_base_tot + 0.35 * sc_cross_tot
        pos_c = np.where(cids[np.argsort(-sc_blend)] == im)[0]
        r_new = int(pos_c[0]) + 1 if len(pos_c) else 999
        pos_p = np.where(cids[np.argsort(-sc_cross_tot)] == im)[0]
        r_pure = int(pos_p[0]) + 1 if len(pos_p) else 999
        r_old = int(ranks_v7[idx_m])
        if r_new <= 25:
            mrr_all += 1.0 / r_new
        if r_pure <= 25:
            mrr_pure += 1.0 / r_pure
        if r_new == 1:
            t1_all += 1
        if r_old != 1 and r_new == 1:
            sw += 1
        elif r_old == 1 and r_new != 1:
            sl += 1

        pos_m = np.where(cids[np.argsort(-sc_mag_tot)] == im)[0]
        r_mag = int(pos_m[0]) + 1 if len(pos_m) else 999
        if r_mag <= 25:
            mrr_mag += 1.0 / r_mag
        if val_is_enp[idx_m]:
            if r_new <= 25:
                mrr_enp += 1.0 / r_new
            if r_mag <= 25:
                mrr_enp_mag += 1.0 / r_mag

    n_all = len(val_mids)
    n_enp = max(1, int(val_is_enp.sum()))
    return {
        "pure_cross_mrr25": round(float(mrr_pure / n_all), 5),
        "timnp_mrr25": round(float(mrr_all / n_all), 5),
        "timnp_top1": round(float(t1_all / n_all), 4),
        "timnp_enp_mrr25": round(float(mrr_enp / n_enp), 5),
        "r1_flips": f"{int(sw)}W/{int(sl)}L",
        "ref_v7_plus_mag_mrr25": round(float(mrr_mag / n_all), 5),
        "ref_v7_plus_mag_enp206": round(float(mrr_enp_mag / n_enp), 5),
        "alpha_mag": round(float(cross_head.alpha_mag.item()), 4),
        "sel_score": round(float(0.65 * (mrr_all / n_all) + 0.35 * (mrr_enp / n_enp)), 5),
    }


def run_stage(
    stage_name: str,
    v7_ckpt_path: Path,
    out_dir: Path,
    data: v7t.V7XInstDataset,
    gstore: v4t.GraphInRamStore,
    mol_smiles: np.ndarray,
    mol_formula: np.ndarray,
    mol_mass: np.ndarray,
    val_cache: dict,
    device: torch.device,
    args,
    is_full_refit: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(v7_ckpt_path, map_location="cpu", weights_only=False)
    v7_model = kit7.V7GraphXInst(ck["cfg"]).to(device).eval()
    v7_model.load_state_dict(ck["state_dict"], strict=True)
    for p in v7_model.parameters():
        p.requires_grad_(False)
    temp = float(ck["cfg"]["temperature"])
    print(f"\n=== [{stage_name}] Loaded frozen V7-G_XINST ep={ck.get('epoch')} ({v7_ckpt_path.name}) ===", flush=True)

    # Select curated hard-isomer training queries (strictly cv_train in CV mode!)
    rng = np.random.default_rng(20261201 if not is_full_refit else 20261202)
    if is_full_refit:
        allowed_mask = (data.in_train == 1)
        paired_mids = data.paired_all_mids
    else:
        allowed_mask = data.cv_train_mask
        paired_mids = data.paired_cv_mids

    np_mids = np.array([m for m in np.where(allowed_mask & (data.is_np == 1))[0] if m in data.by_mol], dtype=np.int64)
    syn_tims_mids = np.array([m for m in np.where(allowed_mask & (data.is_np == 0))[0] if (m in data.by_mol and m in data.by_mol_tims)], dtype=np.int64)
    if args.dry_run:
        np_mids = np_mids[:120]
        paired_mids = paired_mids[:40]
        syn_tims_mids = syn_tims_mids[:40]
    else:
        max_np = min(len(np_mids), args.max_train_np)
        max_syn = min(len(syn_tims_mids), args.max_train_syn)
        np_mids = rng.choice(np_mids, size=max_np, replace=False) if len(np_mids) > max_np else np_mids
        syn_tims_mids = rng.choice(syn_tims_mids, size=max_syn, replace=False) if len(syn_tims_mids) > max_syn else syn_tims_mids

    query_mids = np.unique(np.concatenate([paired_mids.astype(np.int64), np_mids.astype(np.int64), syn_tims_mids.astype(np.int64)]))
    print(f"[{stage_name}] Selected {len(query_mids):,} curated query molecules (paired={len(paired_mids):,}, np={len(np_mids):,}, syn_tims={len(syn_tims_mids):,})", flush=True)

    # Encode all pool g_glob once (~15s on L4) or only relevant subset in dry_run
    if args.dry_run:
        # Fast dry_run: mock random g_glob just for mining speed check
        g_glob_all = rng.standard_normal((len(mol_smiles), 256)).astype(np.float16)
    else:
        g_glob_all = encode_all_pool_glob(v7_model, gstore, device, len(mol_smiles))

    hard_pools = mine_hard_isomer_pools(query_mids, mol_formula, mol_mass, g_glob_all, data.in_train, top_k=args.mine_topk)
    del g_glob_all

    # Enumerate MAGMa v2 fragments (with atom bitmasks!) in parallel for ALL unique mols in train + val Top-25
    uniq_mids = set(hard_pools.keys())
    for arr in hard_pools.values():
        uniq_mids.update(int(x) for x in arr)
    if not is_full_refit:
        for row in val_cache["top25_cids"]:
            uniq_mids.update(int(x) for x in row)
    uniq_list = sorted(uniq_mids)
    t_e = time.time()
    n_workers = min(12, max(2, os.cpu_count() or 4))
    with mp.Pool(n_workers) as pool:
        frag_map = dict(pool.map(_worker_enum_masks, [(c, str(mol_smiles[c])) for c in uniq_list], chunksize=128))
    print(f"[{stage_name}] Enumerated MAGMa v2 + atom bitmasks for {len(uniq_list):,} unique mols in {time.time()-t_e:.1f}s", flush=True)

    ds = CrossPhysTrainDataset(
        query_mids=query_mids,
        hard_pools=hard_pools,
        data=data,
        frag_map=frag_map,
        k_cands=args.k_cands,
        max_peaks_cross=args.max_peaks_cross,
        ppm_sigma=args.ppm_sigma,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.dry_run else min(4, n_workers),
        collate_fn=collate_cross_batch,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    cross_head = kitc.V7CrossPhysHead(
        d_in=int(ck["cfg"]["width"]),
        d_cross=args.d_cross,
        n_heads=4,
        n_layers=2,
        n_cand_phys=8,
        dropout=0.15,
    ).to(device)
    print(f"[{stage_name}] V7CrossPhysHead params = {sum(p.numel() for p in cross_head.parameters())/1e6:.3f}M", flush=True)

    # Step-0 baseline check on TimNP-CV-500 (must reproduce V7 + 1.5*MAGMa v2!)
    best_sel = -1.0
    best_metrics = None
    if not is_full_refit:
        m0 = evaluate_timnp_top25(
            v7_model, cross_head,
            val_cache["val_mids"], val_cache["val_is_enp"], val_cache["top25_cids"], val_cache["ranks_v7"], val_cache["q_weights"],
            data, gstore, frag_map, device, temp, args.max_peaks_cross, args.ppm_sigma,
        )
        print(f"[{stage_name}] Step-0 (zero-init parity): {json.dumps(m0)}", flush=True)
        best_sel = m0["sel_score"]
        best_metrics = m0

    opt = torch.optim.AdamW(cross_head.parameters(), lr=args.lr, weight_decay=2e-2)
    epochs = args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=args.lr * 0.05)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        cross_head.train()
        tot_loss = tot_ce = tot_m = 0.0
        n_steps = 0
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            scores, delta, _, _ = forward_cross_batch(v7_model, cross_head, batch, gstore, data.formula_tgt, device, temp)
            labels = torch.zeros(scores.shape[0], dtype=torch.long, device=device)
            ce = F.cross_entropy(scores, labels)
            hard_neg = scores[:, 1:].max(dim=1).values
            margin_loss = F.relu(0.6 - (scores[:, 0] - hard_neg)).mean()
            reg = 2e-3 * (delta * delta).mean()
            loss = ce + 0.35 * margin_loss + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cross_head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            tot_ce += float(ce.item())
            tot_m += float(margin_loss.item())
            n_steps += 1
        sched.step()
        row = {
            "epoch": ep,
            "loss": round(tot_loss / max(1, n_steps), 4),
            "ce": round(tot_ce / max(1, n_steps), 4),
            "margin": round(tot_m / max(1, n_steps), 4),
            "alpha_mag": round(float(cross_head.alpha_mag.item()), 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "secs": round(time.time() - t_ep, 1),
        }
        if not is_full_refit and (ep % args.eval_every == 0 or ep == epochs):
            ev = evaluate_timnp_top25(
                v7_model, cross_head,
                val_cache["val_mids"], val_cache["val_is_enp"], val_cache["top25_cids"], val_cache["ranks_v7"], val_cache["q_weights"],
                data, gstore, frag_map, device, temp, args.max_peaks_cross, args.ppm_sigma,
            )
            row.update(ev)
            if ev["sel_score"] > best_sel:
                best_sel = ev["sel_score"]
                best_metrics = dict(ev, epoch=ep)
                save_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in cross_head.state_dict().items()}
                torch.save(
                    {"state_dict": save_state, "cfg": cross_head.cfg, "epoch": ep, "val_metrics": best_metrics, "ppm_sigma": args.ppm_sigma, "max_peaks_cross": args.max_peaks_cross, "backbone": v7_ckpt_path.name},
                    out_dir / "best_validation_crossphys.pt",
                )
        print(f"[{stage_name}] {json.dumps(row)}", flush=True)

    if is_full_refit:
        save_state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in cross_head.state_dict().items()}
        torch.save(
            {"state_dict": save_state, "cfg": cross_head.cfg, "epoch": epochs, "ppm_sigma": args.ppm_sigma, "max_peaks_cross": args.max_peaks_cross, "backbone": v7_ckpt_path.name},
            out_dir / "final_crossphys.pt",
        )
        print(f"[{stage_name}] Saved {out_dir / 'final_crossphys.pt'}", flush=True)
    return best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--v7g_dir", type=Path, required=True)
    ap.add_argument("--val_cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--k_cands", type=int, default=8)
    ap.add_argument("--mine_topk", type=int, default=16)
    ap.add_argument("--max_peaks_cross", type=int, default=48)
    ap.add_argument("--max_train_np", type=int, default=24000)
    ap.add_argument("--max_train_syn", type=int, default=6000)
    ap.add_argument("--d_cross", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ppm_sigma", type=float, default=7.0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--skip_full_refit", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [V7-CrossPhys Pipeline] device={device} dry_run={args.dry_run} ===", flush=True)
    data = v7t.V7XInstDataset(args.data, fp_file="mol_fp_v4_taut_r2_packed.npy", max_peaks=96)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz")
    mol_df = pd.read_parquet(args.data / "mol_meta.parquet", columns=["smiles", "formula", "mass"])
    mol_smiles = mol_df["smiles"].to_numpy()
    mol_formula = mol_df["formula"].fillna("").to_numpy()
    mol_mass = mol_df["mass"].to_numpy(dtype=np.float64)

    vc = np.load(args.val_cache, allow_pickle=True)
    val_cache = {
        "val_mids": vc["val_mids"].astype(np.int64),
        "val_is_enp": vc["val_is_enp"].astype(bool),
        "top25_cids": vc["top25_cids"].astype(np.int64),
        "ranks_v7": vc["ranks_v7"].astype(np.int32),
        "q_weights": vc["q_weights"],
    }
    if args.dry_run:
        for k in ("val_mids", "val_is_enp", "top25_cids", "ranks_v7", "q_weights"):
            val_cache[k] = val_cache[k][:12]
        args.epochs = 1
        args.eval_every = 1

    # Stage 1: Strict zero-leakage CV on TimNP-CV-500
    cv_metrics = run_stage(
        "CV-V7_CrossPhys",
        args.v7g_dir / "best_validation_model.pt",
        args.out,
        data, gstore, mol_smiles, mol_formula, mol_mass, val_cache, device, args,
        is_full_refit=False,
    )
    print(f"\n[CV-V7_CrossPhys SUMMARY] {json.dumps(cv_metrics)}", flush=True)

    # Hard GO-GATE: must beat V7 + MAGMa v2 baseline (`ref_v7_plus_mag_mrr25`) on TimNP-CV-500!
    ref_sel = 0.65 * cv_metrics["ref_v7_plus_mag_mrr25"] + 0.35 * cv_metrics["ref_v7_plus_mag_enp206"]
    go = (cv_metrics["sel_score"] >= ref_sel + 0.002) and (not args.dry_run) and (not args.skip_full_refit)
    print(f"[GO-GATE-V7-CROSSPHYS] best_sel={cv_metrics['sel_score']:.5f} vs V7+MAGMa_ref={ref_sel:.5f} (delta={cv_metrics['sel_score']-ref_sel:+.5f}) -> {'PASS' if go else 'HOLD/DRY'}", flush=True)

    if go:
        args_full = copy.deepcopy(args)
        args_full.epochs = min(14, max(6, int(cv_metrics.get("epoch", 8)) + 2))
        run_stage(
            "FULL-V7_CrossPhys",
            args.v7g_dir / "final_model.pt",
            args.out,
            data, gstore, mol_smiles, mol_formula, mol_mass, val_cache, device, args_full,
            is_full_refit=True,
        )


if __name__ == "__main__":
    main()
