#!/usr/bin/env python3
"""Train V11-MultiSpec-IsomerCrossPhys-GPS: End-to-End Hybrid GPS Graph Transformer +
Multi-Spectrum Cross-CE/Polarity Peak Transformer + GPU-Tensorized 8-Channel Retention &
Lost-Substituent Neutral-Loss Bidirectional Peak<->Atom Cross-Attention.

Zero-leakage validation on TimNP-CV-500 (500 strictly Murcko-held-out real Enveda timsTOF NPs,
206 enveda-np-examples), trained STRICTLY on REAL MEASURED same-formula structural isomers
from train.parquet (ZERO pool negatives -> ZERO train_vs_pool decoy shortcut!).

Measures:
  1. Standalone V11_CV (ALL500, Top1, ENP-206, MW<300, NEG)
  2. Within-molecule correlation vs V10_CV and V9_CV (proving true paradigm orthogonality)
  3. Zero-leakage 3-model ensemble V10_CV + V9_CV + V11_CV vs V10_CV + V9_CV (0.83266!)
Automatically triggers Stage 2 FULL refit (all 275,810 train mols) upon passing strict GO-GATE!
"""
from __future__ import annotations

import argparse
import gc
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

LOOP = Path(__file__).resolve().parent
if str(LOOP) not in sys.path:
    sys.path.insert(0, str(LOOP))

import magma_v2_kit as mk
import train_v4_timsclean as v4t
import v6_phys_kit as kit6
import v11_isomer_crossphys_kit as kit11

_MORGAN_GEN = None


def _get_morgan_gen():
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    return _MORGAN_GEN


class LightV11Data:
    def __init__(self, data_dir: Path):
        t0 = time.time()
        mm = pd.read_parquet(data_dir / "mol_meta.parquet", columns=["smiles", "in_train", "is_np", "formula", "mass"])
        self.smiles = mm["smiles"].to_numpy()
        self.in_train = mm["in_train"].to_numpy(dtype=np.uint8)
        self.is_np = mm["is_np"].to_numpy(dtype=np.uint8)
        self.formula = mm["formula"].astype(str).to_numpy()
        self.mass = mm["mass"].to_numpy(dtype=np.float32)

        sm = np.load(data_dir / "spec_meta.npz")
        self.mol_idx = sm["mol_idx"].astype(np.int32)
        self.prec_mz = sm["prec_mz"].astype(np.float32)
        self.ce_ev = sm["ce_ev"].astype(np.float32)
        self.ce_known = sm["ce_known"].astype(np.float32)
        self.adduct_id = sm["adduct_id"].astype(np.int32)
        self.pol = sm["pol"].astype(np.int8)

        self.spec_ptr = np.load(data_dir / "spec_ptr.npy")
        self.peak_mz = np.load(data_dir / "peak_mz.npy", mmap_mode="r")
        self.peak_int = np.load(data_dir / "peak_int.npy", mmap_mode="r")
        self.spec_is_tims = np.load(data_dir / "spec_is_tims.npy").astype(np.uint8)

        tm = np.load(data_dir / "timnp_cv500_meta.npz")
        self.cv_train_mids = np.where(tm["cv_train_mask"])[0].astype(np.int64)
        self.all_tr_mids = np.where(self.in_train == 1)[0].astype(np.int64)

        # Build fast per-molecule spectrum index (all spectra & timsTOF-only spectra)
        # Keep only valid MS2 spectra (prec_mz > 0, at least 2 peaks)
        n_pk = self.spec_ptr[1:] - self.spec_ptr[:-1]
        ok_sp = (self.prec_mz > 40.0) & (n_pk >= 2)
        ok_sids = np.flatnonzero(ok_sp)
        order = np.argsort(self.mol_idx[ok_sids], kind="mergesort")
        s_sids = ok_sids[order].astype(np.int32)
        s_mols = self.mol_idx[s_sids]

        n_mols = len(self.in_train)
        counts = np.bincount(s_mols, minlength=n_mols)
        self.mol_sp_ptr = np.zeros(n_mols + 1, dtype=np.int64)
        np.cumsum(counts, out=self.mol_sp_ptr[1:])
        self.mol_sp_sids = s_sids

        # Pre-mark which molecules have >=1 timsTOF spectrum
        self.mol_has_tims = np.zeros(n_mols, dtype=bool)
        tims_mols = self.mol_idx[ok_sids[self.spec_is_tims[ok_sids] == 1]]
        self.mol_has_tims[tims_mols] = True

        # TimNP-CV-500 validation timsTOF spectra per molecule
        self.by_mol_tims = defaultdict(list)
        val_set = set(int(x) for x in tm["timnp_val_mids"])
        mask_val = ok_sp & (self.spec_is_tims == 1) & np.isin(self.mol_idx, list(val_set))
        for sid in np.flatnonzero(mask_val):
            self.by_mol_tims[int(self.mol_idx[sid])].append(int(sid))

        print(
            f"[v11-data] Loaded in {time.time()-t0:.1f}s: mols={n_mols:,}, valid_specs={len(ok_sids):,}, "
            f"cv_tr={len(self.cv_train_mids):,}, all_tr={len(self.all_tr_mids):,}",
            flush=True,
        )


def _enum_worker_v11(args):
    mid, smi, max_frags = args
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=max_frags - 1, return_masks=True)
    # Also compute fast 256-bit Morgan FP packed into 4 uint64s for hard same-formula isomer mining!
    fp_u64 = np.zeros(4, dtype=np.uint64)
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        try:
            bv = _get_morgan_gen().GetFingerprint(mol)
            arr = np.zeros((256,), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            fp_u64 = np.packbits(arr).view(np.uint64).copy()
        except Exception:
            pass
    if fi is None or len(fi["mass"]) == 0:
        return mid, (None, fp_u64)
    rec = (
        fi["mass"].astype(np.float32),
        fi["cost"].astype(np.float32),
        fi["depth"].astype(np.uint8),
        fi["mask_lo"],
        fi["mask_hi"],
        int(fi["n_atoms"]),
        float(fi["tot_mass"]),
    )
    return mid, (rec, fp_u64)


def unpack_compact_finfo_v11(rec, max_atoms: int = 96, max_frags: int = 192):
    if rec is None:
        return (
            np.zeros((1, max_atoms), dtype=np.float32),
            np.array([100.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0], dtype=np.uint8),
            0,
        )
    mass, cost, depth, mlo, mhi, n_atoms, tot_mass = rec
    na_tot = max(1, min(max_atoms, int(n_atoms)))
    lim = max(1, max_frags - 1)
    if len(mass) > lim:
        keep_idx = np.argsort(cost, kind="mergesort")[:lim]
        keep_idx.sort()
        mass, cost, depth, mlo, mhi = mass[keep_idx], cost[keep_idx], depth[keep_idx], mlo[keep_idx], mhi[keep_idx]
    F_sub = len(mass)
    F = F_sub + 1
    m_ret = np.zeros((F, max_atoms), dtype=np.float32)
    m_ret[0, :na_tot] = 1.0

    n_lo = min(64, na_tot)
    bits_lo = (np.uint64(1) << np.arange(n_lo, dtype=np.uint64))[None, :]
    m_ret[1:, :n_lo] = ((mlo[:, None] & bits_lo) != 0).astype(np.float32)
    if na_tot > 64:
        n_hi = na_tot - 64
        bits_hi = (np.uint32(1) << np.arange(n_hi, dtype=np.uint32))[None, :]
        m_ret[1:, 64:na_tot] = ((mhi[:, None] & bits_hi) != 0).astype(np.float32)

    all_mass = np.empty(F, dtype=np.float32)
    all_mass[0] = float(tot_mass)
    all_mass[1:] = mass
    all_cost = np.empty(F, dtype=np.float32)
    all_cost[0] = 0.0
    all_cost[1:] = cost
    all_depth = np.empty(F, dtype=np.uint8)
    all_depth[0] = 0
    all_depth[1:] = depth
    return m_ret, all_mass, all_cost, all_depth, F


_POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _tanimoto_batch_u64(q_u64: np.ndarray, cand_u64: np.ndarray) -> np.ndarray:
    """Fast vectorized 256-bit Tanimoto between q_u64 (4,) and cand_u64 (M, 4)."""
    inter = np.bitwise_and(cand_u64, q_u64[None, :]).view(np.uint8)
    union = np.bitwise_or(cand_u64, q_u64[None, :]).view(np.uint8)
    ni = _POP_LUT[inter].sum(axis=1).astype(np.float32)
    nu = _POP_LUT[union].sum(axis=1).astype(np.float32)
    return ni / np.maximum(nu, 1.0)


class IsomerIndex:
    """Strictly train-only same-formula + closest-mass isomer index (ZERO pool molecules!)."""

    def __init__(self, data: LightV11Data, allowed_mids: np.ndarray, fp_map: dict[int, np.ndarray]):
        # Filter to allowed molecules that actually have >=1 valid spectrum AND cleavage record
        has_sp = (data.mol_sp_ptr[allowed_mids + 1] - data.mol_sp_ptr[allowed_mids]) > 0
        self.mids = allowed_mids[has_sp].astype(np.int64)

        by_f = defaultdict(list)
        for m in self.mids:
            by_f[data.formula[m]].append(int(m))
        self.by_formula = {f: np.array(v, dtype=np.int64) for f, v in by_f.items()}

        masses = data.mass[self.mids]
        ord_m = np.argsort(masses, kind="mergesort")
        self.mass_sorted_mids = self.mids[ord_m]
        self.mass_sorted_vals = masses[ord_m]

        # Dense FP lookup table for allowed mids
        self.mid_to_pos = {int(m): i for i, m in enumerate(self.mids)}
        self.fp_mat = np.zeros((len(self.mids), 4), dtype=np.uint64)
        for i, m in enumerate(self.mids):
            fp = fp_map.get(int(m))
            if fp is not None:
                self.fp_mat[i] = fp

        # Sampling weights: upweight timsTOF (4x), NP (2x), and rich formula groups (1.5x)
        w = np.ones(len(self.mids), dtype=np.float64)
        w *= np.where(data.mol_has_tims[self.mids], 4.0, 1.0)
        w *= np.where(data.is_np[self.mids] == 1, 2.0, 1.0)
        f_sz = np.array([len(self.by_formula[data.formula[m]]) for m in self.mids], dtype=np.int32)
        w *= np.where(f_sz >= 3, 1.5, 1.0)
        self.sample_probs = w / w.sum()
        self.formula_of_mid = data.formula
        self.mass_of_mid = data.mass

    def sample_epoch_anchors(self, n_anchors: int, rng: np.random.Generator) -> np.ndarray:
        ix = rng.choice(len(self.mids), size=n_anchors, replace=True, p=self.sample_probs)
        return self.mids[ix]

    def sample_negatives(self, anchor_mid: int, n_neg: int, rng: np.random.Generator) -> list[int]:
        """Sample `n_neg` REAL MEASURED training isomers (mixing hard Tanimoto + diverse same-formula)."""
        f = self.formula_of_mid[anchor_mid]
        grp = self.by_formula.get(f)
        negs: list[int] = []

        if grp is not None and len(grp) > 1:
            others = grp[grp != anchor_mid]
            if len(others) <= n_neg:
                negs.extend(int(x) for x in others)
            else:
                # Mix hard Tanimoto-similar same-formula isomers (60%) + diverse same-formula (40%)!
                n_hard = max(1, (n_neg * 3) // 5)
                n_rand = n_neg - n_hard
                # Subsample large formula groups (e.g. > 128) before Tanimoto to stay O(1) fast
                pool = others if len(others) <= 128 else rng.choice(others, size=128, replace=False)
                q_pos = self.mid_to_pos.get(int(anchor_mid))
                if q_pos is not None:
                    p_pos = np.array([self.mid_to_pos[int(x)] for x in pool], dtype=np.int64)
                    tans = _tanimoto_batch_u64(self.fp_mat[q_pos], self.fp_mat[p_pos])
                    # Pick from top-20 hardest (excluding exact Tanimoto==1.0 duplicates if possible)
                    top_k = min(len(pool), max(n_hard * 4, 16))
                    top_ix = np.argsort(-tans)[:top_k]
                    chosen_hard = rng.choice(pool[top_ix], size=min(n_hard, len(top_ix)), replace=False)
                    negs.extend(int(x) for x in chosen_hard)
                used = set(negs)
                rem = np.array([int(x) for x in others if int(x) not in used], dtype=np.int64)
                if len(rem) > 0 and n_rand > 0:
                    chosen_r = rng.choice(rem, size=min(n_rand, len(rem)), replace=False)
                    negs.extend(int(x) for x in chosen_r)

        # Fill any remaining slots with closest-mass REAL train molecules (ZERO pool!)
        if len(negs) < n_neg:
            m0 = float(self.mass_of_mid[anchor_mid])
            pos = int(np.searchsorted(self.mass_sorted_vals, m0))
            lo = max(0, pos - 40)
            hi = min(len(self.mass_sorted_mids), pos + 40)
            used = set(negs) | {int(anchor_mid)}
            cands = [int(x) for x in self.mass_sorted_mids[lo:hi] if int(x) not in used]
            if cands:
                take = min(n_neg - len(negs), len(cands))
                picked = rng.choice(cands, size=take, replace=False)
                negs.extend(int(x) for x in picked)

        return negs[:n_neg]


class V11IsomerSlateDataset(Dataset):
    def __init__(
        self,
        anchor_mids: np.ndarray,
        data: LightV11Data,
        iso_idx: IsomerIndex,
        frag_map: dict,
        K: int = 6,
        max_specs: int = 4,
        peaks_per_spec: int = 32,
        max_frags: int = 192,
        seed: int = 0,
    ):
        self.anchors = anchor_mids
        self.data = data
        self.iso_idx = iso_idx
        self.frag_map = frag_map
        self.K = K
        self.max_specs = max_specs
        self.peaks_per_spec = peaks_per_spec
        self.max_frags = max_frags
        self.seed = seed

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 1000003)
        anchor = int(self.anchors[idx])
        negs = self.iso_idx.sample_negatives(anchor, self.K - 1, rng)
        cids = [anchor] + negs
        cvalid = [True] * len(cids)
        while len(cids) < self.K:
            cids.append(anchor)
            cvalid.append(False)

        # Sample M in {1, 2, 3, 4} spectra of anchor (20% M=1, 25% M=2, 25% M=3, 30% M=4)
        a_lo, a_hi = int(self.data.mol_sp_ptr[anchor]), int(self.data.mol_sp_ptr[anchor + 1])
        all_sids = self.data.mol_sp_sids[a_lo:a_hi]
        m_draw = int(rng.choice([1, 2, 3, 4], p=[0.20, 0.25, 0.25, 0.30]))
        m_draw = min(m_draw, self.max_specs, len(all_sids))

        # 85% prefer timsTOF if available, 15% mix all instruments for Clean/Orbitrap robustness
        t_flags = self.data.spec_is_tims[all_sids]
        if t_flags.any() and rng.random() < 0.85:
            pool_sids = all_sids[t_flags == 1]
        else:
            pool_sids = all_sids
        if len(pool_sids) > 24:
            pool_sids = rng.choice(pool_sids, size=24, replace=False)

        sel_rel = kit11.select_diverse_spectra_indices(
            self.data.adduct_id[pool_sids],
            self.data.pol[pool_sids],
            self.data.ce_ev[pool_sids],
            self.data.spec_is_tims[pool_sids],
            max_specs=m_draw,
            rng=rng,
        )
        chosen_sids = [int(pool_sids[i]) for i in sel_rel]

        spec_tuples = []
        do_aug = rng.random() < 0.35
        for sid in chosen_sids:
            sa, sb = int(self.data.spec_ptr[sid]), int(self.data.spec_ptr[sid + 1])
            mz = np.array(self.data.peak_mz[sa:sb], dtype=np.float64, copy=True)
            it = np.array(self.data.peak_int[sa:sb], dtype=np.float64, copy=True)
            prec = float(self.data.prec_mz[sid])
            if do_aug and len(mz) >= 5:
                # Physically realistic mild instrument augmentation (±2.5 ppm jitter, ±10% rel int, 8% minor-peak drop)
                mz *= (1.0 + rng.normal(0.0, 2.5e-6, size=len(mz)))
                it *= np.clip(1.0 + rng.normal(0.0, 0.10, size=len(it)), 0.5, 1.5)
                mx = float(it.max()) if len(it) > 0 else 1.0
                if mx > 0:
                    keep = (it / mx >= 0.15) | (rng.random(len(it)) > 0.08)
                    if keep.sum() >= 3:
                        mz, it = mz[keep], it[keep]
            # 10% dropout on is_tims flag so Orbitrap/Clean spectra stay well-calibrated
            itims = 0.0 if rng.random() < 0.10 else float(self.data.spec_is_tims[sid])
            spec_tuples.append((
                mz, it, prec,
                int(self.data.adduct_id[sid]),
                int(self.data.pol[sid]),
                float(self.data.ce_ev[sid]),
                float(self.data.ce_known[sid]),
                itims,
            ))

        packed = kit11.pack_multi_spectra_peaks(
            spec_tuples, max_specs=self.max_specs, peaks_per_spec=self.peaks_per_spec, obs_min_rel=0.002
        )

        # Unpack compact cleavage records for K candidates
        frags = [unpack_compact_finfo_v11(self.frag_map.get(c), max_atoms=96, max_frags=self.max_frags) for c in cids]
        return {
            "cids": np.array(cids, dtype=np.int64),
            "cvalid": np.array(cvalid, dtype=bool),
            "packed": packed,
            "frags": frags,
        }


def collate_v11_batch(items: list[dict]) -> dict:
    B = len(items)
    K = len(items[0]["cids"])
    all_cids = np.concatenate([it["cids"] for it in items], axis=0)  # (B*K,)
    cvalid = torch.from_numpy(np.stack([it["cvalid"] for it in items], axis=0))  # (B, K)

    sbatch = {}
    for k in items[0]["packed"]:
        sbatch[k] = torch.from_numpy(np.stack([it["packed"][k] for it in items], axis=0))

    # Trim P_tot to batch max valid peak length (saves huge compute on small/single-spec batches!)
    max_p = int(sbatch["pk_valid"].sum(dim=1).max().item())
    max_p = max(max_p, 1)
    for k in sbatch:
        sbatch[k] = sbatch[k][:, :max_p].contiguous()

    # Pack cleavage arrays for B*K candidates
    flat_frags = [f for it in items for f in it["frags"]]
    max_f = max(max(f[4] for f in flat_frags), 1)
    N = B * K
    m_ret = torch.zeros((N, max_f, 96), dtype=torch.float32)
    f_mass = torch.zeros((N, max_f), dtype=torch.float32)
    f_cost = torch.zeros((N, max_f), dtype=torch.float32)
    f_depth = torch.zeros((N, max_f), dtype=torch.uint8)
    f_valid = torch.zeros((N, max_f), dtype=torch.bool)
    for i, (mr, fm, fc, fd, fn) in enumerate(flat_frags):
        if fn > 0:
            m_ret[i, :fn] = torch.from_numpy(mr)
            f_mass[i, :fn] = torch.from_numpy(fm)
            f_cost[i, :fn] = torch.from_numpy(fc)
            f_depth[i, :fn] = torch.from_numpy(fd)
            f_valid[i, :fn] = True

    return {
        "all_cids": all_cids,
        "cvalid": cvalid,
        "K": K,
        "sbatch": sbatch,
        "m_ret": m_ret,
        "f_mass": f_mass,
        "f_cost": f_cost,
        "f_depth": f_depth,
        "f_valid": f_valid,
    }


def _z(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / s if s > 1e-8 else np.zeros_like(a, dtype=np.float64)


@torch.inference_mode()
def evaluate_timnp_v11(
    model: kit11.V11MultiSpecIsomerCrossPhys,
    val_mids: np.ndarray,
    val_is_enp: np.ndarray,
    top25_cids: np.ndarray,
    v9_cv_scores: np.ndarray | None,
    v10_cv_scores: np.ndarray | None,
    data: LightV11Data,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    device: torch.device,
    max_frags: int = 192,
    max_mols: int = 0,
) -> tuple[dict, np.ndarray]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    max_specs = int(model.cfg["max_specs"])
    pps = int(model.cfg["peaks_per_spec"])

    N = len(val_mids) if max_mols <= 0 else min(len(val_mids), max_mols)
    K_tot = top25_cids.shape[1]
    scores_mat = np.zeros((N, K_tot), dtype=np.float32)

    mrr_v11 = t1_v11 = mrr_enp = mrr_mw300 = mrr_neg = 0.0
    mrr_e910 = mrr_e91011 = t1_e91011 = mrr_e91011_enp = 0.0
    n_enp = n_mw300 = n_neg = 0
    corrs_10, corrs_9 = [], []

    for i in range(N):
        im = int(val_mids[i])
        cids = top25_cids[i]
        K = len(cids)
        sids = data.by_mol_tims[im]

        # Deterministic diverse multi-spectrum selection (spreads polarity + CE!)
        sel_rel = kit11.select_diverse_spectra_indices(
            [int(data.adduct_id[s]) for s in sids],
            [int(data.pol[s]) for s in sids],
            [float(data.ce_ev[s]) for s in sids],
            [int(data.spec_is_tims[s]) for s in sids],
            max_specs=max_specs,
            rng=None,
        )
        spec_tuples = []
        has_neg = False
        for ri in sel_rel:
            sid = sids[ri]
            sa, sb = int(data.spec_ptr[sid]), int(data.spec_ptr[sid + 1])
            pol_i = int(data.pol[sid])
            if pol_i < 0:
                has_neg = True
            spec_tuples.append((
                data.peak_mz[sa:sb].astype(np.float64),
                data.peak_int[sa:sb].astype(np.float64),
                float(data.prec_mz[sid]),
                int(data.adduct_id[sid]),
                pol_i,
                float(data.ce_ev[sid]),
                float(data.ce_known[sid]),
                1.0,
            ))
        packed = kit11.pack_multi_spectra_peaks(spec_tuples, max_specs=max_specs, peaks_per_spec=pps, obs_min_rel=0.002)
        max_p = max(int(packed["pk_valid"].sum()), 1)
        sbatch = {k: torch.from_numpy(v[:max_p]).unsqueeze(0).to(device) for k, v in packed.items()}

        gb = gstore.collate_ids(cids, device)
        frags = [unpack_compact_finfo_v11(frag_map.get(int(c)), max_atoms=96, max_frags=max_frags) for c in cids]
        max_f = max(max(f[4] for f in frags), 1)
        m_ret = torch.zeros((K, max_f, 96), dtype=torch.float32, device=device)
        f_mass = torch.zeros((K, max_f), dtype=torch.float32, device=device)
        f_cost = torch.zeros((K, max_f), dtype=torch.float32, device=device)
        f_depth = torch.zeros((K, max_f), dtype=torch.uint8, device=device)
        f_valid = torch.zeros((K, max_f), dtype=torch.bool, device=device)
        for ci, (mr, fm, fc, fd, fn) in enumerate(frags):
            if fn > 0:
                m_ret[ci, :fn] = torch.from_numpy(mr).to(device)
                f_mass[ci, :fn] = torch.from_numpy(fm).to(device)
                f_cost[ci, :fn] = torch.from_numpy(fc).to(device)
                f_depth[ci, :fn] = torch.from_numpy(fd).to(device)
                f_valid[ci, :fn] = True

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits, _, _ = model.forward_slates(sbatch, gb, m_ret, f_mass, f_cost, f_depth, f_valid, K=K, edge_drop=0.0)
        sc = logits[0].float().cpu().numpy()
        scores_mat[i] = sc

        pos_true = np.where(cids == im)[0]
        if len(pos_true) == 0:
            if val_is_enp[i]: n_enp += 1
            continue
        ti = int(pos_true[0])
        is_enp = bool(val_is_enp[i])
        if is_enp: n_enp += 1
        is_mw300 = float(data.mass[im]) < 300.0
        if is_mw300: n_mw300 += 1

        def _rr(arr):
            rk = 1 + int(np.sum(arr > arr[ti]))
            return (1.0 / rk if rk <= 25 else 0.0), rk

        r11, rk11 = _rr(sc)
        mrr_v11 += r11
        t1_v11 += float(rk11 == 1)
        if is_enp: mrr_enp += r11
        if is_mw300: mrr_mw300 += r11
        if has_neg:
            mrr_neg += r11
            n_neg += 1

        if v9_cv_scores is not None and v10_cv_scores is not None:
            z9 = _z(v9_cv_scores[i])
            z10 = _z(v10_cv_scores[i])
            z11 = _z(sc)
            if np.std(z11) > 1e-6 and np.std(z10) > 1e-6:
                corrs_10.append(float(np.corrcoef(z11, z10)[0, 1]))
            if np.std(z11) > 1e-6 and np.std(z9) > 1e-6:
                corrs_9.append(float(np.corrcoef(z11, z9)[0, 1]))
            e910 = 0.65 * z10 + 0.35 * z9
            e91011 = 0.48 * z10 + 0.27 * z9 + 0.25 * z11
            r910, _ = _rr(e910)
            r3, rk3 = _rr(e91011)
            mrr_e910 += r910
            mrr_e91011 += r3
            t1_e91011 += float(rk3 == 1)
            if is_enp: mrr_e91011_enp += r3

    res = {
        "v11_mrr25": round(mrr_v11 / max(1, N), 5),
        "v11_top1": round(t1_v11 / max(1, N), 4),
        "v11_enp206": round(mrr_enp / max(1, n_enp), 5),
        "v11_mw300": round(mrr_mw300 / max(1, n_mw300), 5),
        "v11_neg": round(mrr_neg / max(1, n_neg), 5),
        "corr_v10": round(float(np.mean(corrs_10)) if corrs_10 else 0.0, 4),
        "corr_v9": round(float(np.mean(corrs_9)) if corrs_9 else 0.0, 4),
        "ens910_ref": round(mrr_e910 / max(1, N), 5),
        "ens91011_mrr25": round(mrr_e91011 / max(1, N), 5),
        "ens91011_top1": round(t1_e91011 / max(1, N), 4),
        "ens91011_enp206": round(mrr_e91011_enp / max(1, n_enp), 5),
    }
    res["sel_score"] = round(0.45 * res["v11_mrr25"] + 0.55 * res["ens91011_mrr25"], 5)
    return res, scores_mat


def run_stage(
    stage_name: str,
    data: LightV11Data,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    fp_map: dict,
    train_mids: np.ndarray,
    val_cache: dict | None,
    device: torch.device,
    epochs: int,
    epoch_anchors: int,
    batch_size: int,
    K_slate: int,
    lr: float,
    out_dir: Path,
    save_name: str,
    dry_run: bool = False,
):
    model = kit11.V11MultiSpecIsomerCrossPhys({
        "d": 256, "gnn_layers": 6, "spec_layers": 3, "cross_layers": 3,
        "n_heads": 8, "dropout": 0.10, "ppm_sigma": 8.0, "max_specs": 4, "peaks_per_spec": 32,
    }).to(device)
    print(
        f"[{stage_name}-V11_ISO] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M, "
        f"epochs={epochs}, bs={batch_size}, K={K_slate}, anchors/ep={epoch_anchors:,}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    iso_idx = IsomerIndex(data, train_mids, fp_map)
    rng = np.random.default_rng(20261203 if stage_name == "CV" else 20261293)
    n_workers = 0  # fork: Windows CPU single-process loader (no spawn copies of 12.3M model)

    best_sel = -1.0
    best_metrics = {}
    best_ep = epochs

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        if ep <= 2:
            ep_lr = lr * (ep / 2.0)
        else:
            prog = (ep - 2) / max(1, epochs - 2)
            ep_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = ep_lr

        anchors = iso_idx.sample_epoch_anchors(epoch_anchors, rng)
        ds = V11IsomerSlateDataset(
            anchors, data, iso_idx, frag_map, K=K_slate, max_specs=4, peaks_per_spec=32,
            max_frags=192, seed=int(rng.integers(0, 1_000_000_000)),
        )
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=n_workers,
            collate_fn=collate_v11_batch, pin_memory=(device.type == "cuda"), drop_last=(not dry_run),
        )

        tot_l = tot_li = tot_lg = tot_acc = 0.0
        n_b = 0
        for batch in dl:
            gb = gstore.collate_ids(batch["all_cids"], device)
            sbatch = {k: v.to(device, non_blocking=True) for k, v in batch["sbatch"].items()}
            cvalid = batch["cvalid"].to(device, non_blocking=True)
            m_ret = batch["m_ret"].to(device, non_blocking=True)
            f_mass = batch["f_mass"].to(device, non_blocking=True)
            f_cost = batch["f_cost"].to(device, non_blocking=True)
            f_depth = batch["f_depth"].to(device, non_blocking=True)
            f_valid = batch["f_valid"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits, zs, zm = model.forward_slates(
                    sbatch, gb, m_ret, f_mass, f_cost, f_depth, f_valid, K=batch["K"], edge_drop=0.05
                )
            loss, l_iso, l_glob = kit11.v11_isomer_loss(
                logits, cvalid, zs, zm, model.log_tau_iso, model.log_tau_glob, w_glob=0.15, label_smoothing=0.03
            )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            with torch.no_grad():
                pred_top = logits.masked_fill(~cvalid, -1e4).argmax(dim=1)
                acc = (pred_top == 0).float().mean().item()
            tot_l += float(loss.item())
            tot_li += float(l_iso.item())
            tot_lg += float(l_glob.item())
            tot_acc += float(acc)
            n_b += 1
            if dry_run and n_b >= 2:
                break

        log_d = {
            "epoch": ep,
            "loss": round(tot_l / max(1, n_b), 4),
            "l_iso": round(tot_li / max(1, n_b), 4),
            "l_glob": round(tot_lg / max(1, n_b), 4),
            "tr_acc": round(tot_acc / max(1, n_b), 4),
            "lr": round(ep_lr, 6),
            "secs": round(time.time() - t0, 1),
        }

        if val_cache is not None and (dry_run or (ep >= 2 and ep % 2 == 0) or ep == epochs):
            ev_t0 = time.time()
            ev_m, sc_mat = evaluate_timnp_v11(
                model, val_cache["val_mids"], val_cache["val_is_enp"], val_cache["top25_cids"],
                val_cache.get("v9_scores"), val_cache.get("v10_scores"),
                data, gstore, frag_map, device, max_mols=8 if dry_run else 0,
            )
            ev_m["eval_s"] = round(time.time() - ev_t0, 1)
            log_d.update(ev_m)
            if ev_m["sel_score"] > best_sel:
                best_sel = ev_m["sel_score"]
                best_metrics = dict(ev_m, epoch=ep)
                best_ep = ep
                sd_fp16 = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
                torch.save({"cfg": model.cfg, "state_dict": sd_fp16, "epoch": ep, "val": best_metrics}, out_dir / save_name)
                if not dry_run:
                    np.savez_compressed(out_dir / "v11_cv500_scores.npz", v11_score=sc_mat)

        if val_cache is None and (dry_run or ep % 3 == 0 or ep == epochs):
            sd_fp16 = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
            torch.save({"cfg": model.cfg, "state_dict": sd_fp16, "epoch": ep, "val": None}, out_dir / save_name)
            log_d["saved"] = True

        print(f"[{stage_name}-V11_ISO] {json.dumps(log_d)}", flush=True)

    return best_metrics, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--top25_cache", type=Path, required=True)
    ap.add_argument("--v9_cv_scores", type=Path, default=None)
    ap.add_argument("--v10_cv_scores", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--cv_epochs", type=int, default=18)
    ap.add_argument("--full_epochs", type=int, default=18)
    ap.add_argument("--epoch_anchors", type=int, default=72000)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--k_slate", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--skip_cv", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    print(f"[V11-MultiSpec-IsomerCrossPhys-GPS] device={device}, dry_run={args.dry_run}", flush=True)

    data = LightV11Data(args.data_dir)
    gstore = v4t.GraphInRamStore(args.data_dir / "mol_graphs_715k.npz")

    cache = np.load(args.top25_cache, allow_pickle=True)
    v9_sc = np.load(args.v9_cv_scores)["v9_c75"] if (args.v9_cv_scores and args.v9_cv_scores.is_file()) else None
    v10_sc = np.load(args.v10_cv_scores)["v10_c75"] if (args.v10_cv_scores and args.v10_cv_scores.is_file()) else None
    print(f"[v11-data] Loaded ref CV scores: v9={None if v9_sc is None else v9_sc.shape}, v10={None if v10_sc is None else v10_sc.shape}", flush=True)
    val_cache = {
        "val_mids": cache["val_mids"],
        "val_is_enp": cache["val_is_enp"],
        "top25_cids": cache["top25_cids"],
        "v9_scores": v9_sc,
        "v10_scores": v10_sc,
    }

    t0 = time.time()
    if args.dry_run:
        mids_need = sorted(set(int(m) for m in data.cv_train_mids[:600]) | set(int(c) for c in val_cache["top25_cids"][:8].reshape(-1)))
        n_proc = 4
    else:
        mids_need = sorted(set(int(m) for m in data.all_tr_mids) | set(int(c) for c in val_cache["top25_cids"].reshape(-1)))
        n_proc = min(12, os.cpu_count() or 4)

    frag_map, fp_map = {}, {}
    with mp.Pool(n_proc) as pool:
        for mid, (rec, fp_u64) in pool.map(_enum_worker_v11, [(m, str(data.smiles[m]), 192) for m in mids_need], chunksize=128):
            frag_map[mid] = rec
            fp_map[mid] = fp_u64
    print(f"[V11-ISO] Enumerated {len(frag_map):,} mols (cleavage + 256b Morgan) in {time.time()-t0:.1f}s", flush=True)

    if args.skip_cv:
        best_ep = args.full_epochs
        print("[V11-ISO] --skip_cv set: jumping directly to Stage 2 FULL refit", flush=True)
    else:
        cv_mids = data.cv_train_mids[:600] if args.dry_run else data.cv_train_mids
        best_cv, best_ep = run_stage(
            "CV", data, gstore, frag_map, fp_map, cv_mids, val_cache, device,
            epochs=1 if args.dry_run else args.cv_epochs,
            epoch_anchors=96 if args.dry_run else args.epoch_anchors,
            batch_size=8 if args.dry_run else args.batch_size,
            K_slate=args.k_slate, lr=args.lr, out_dir=args.out_dir,
            save_name="best_validation_v11_isomercross.pt", dry_run=args.dry_run,
        )
        print(f"[CV-V11_ISO SUMMARY] {json.dumps(best_cv)}", flush=True)

        # Strict GO-GATE: MUST meaningfully boost our champion V9+V10 (0.83266) OR achieve elite standalone isomer MRR!
        e3 = float(best_cv.get("ens91011_mrr25", 0.0))
        e2 = float(best_cv.get("ens910_ref", 0.83266))
        v11_m = float(best_cv.get("v11_mrr25", 0.0))
        passed = args.dry_run or ((e3 >= e2 + 0.0020) and (v11_m >= 0.720)) or (v11_m >= 0.810)
        print(
            f"[GO-GATE-V11-ISO] v11={v11_m:.5f} | ens91011={e3:.5f} vs ens910={e2:.5f} (delta={e3-e2:+.5f}) -> "
            f"{'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        if not passed:
            sys.exit(0)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    full_eps = 1 if args.dry_run else min(args.full_epochs, max(16, best_ep + 2))
    full_mids = data.all_tr_mids[:600] if args.dry_run else data.all_tr_mids
    run_stage(
        "FULL", data, gstore, frag_map, fp_map, full_mids, None, device,
        epochs=full_eps,
        epoch_anchors=96 if args.dry_run else args.epoch_anchors,
        batch_size=8 if args.dry_run else args.batch_size,
        K_slate=args.k_slate, lr=args.lr, out_dir=args.out_dir,
        save_name="final_v11_isomercross.pt", dry_run=args.dry_run,
    )

    check_fns = ["final_v11_isomercross.pt"] if args.skip_cv else ["best_validation_v11_isomercross.pt", "final_v11_isomercross.pt"]
    for fn in check_fns:
        ck = torch.load(args.out_dir / fn, map_location="cpu", weights_only=False)
        m_chk = kit11.V11MultiSpecIsomerCrossPhys(ck["cfg"])
        m_chk.load_state_dict(ck["state_dict"], strict=True)
        print(f"[VERIFY] {fn} strict=True OK! ({(args.out_dir/fn).stat().st_size/1e6:.2f} MB, ep={ck['epoch']})", flush=True)


if __name__ == "__main__":
    main()
