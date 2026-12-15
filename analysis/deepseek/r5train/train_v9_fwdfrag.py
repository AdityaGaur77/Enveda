#!/usr/bin/env python3
"""Train V9-TIMS-FwdFrag-Coalesced: Physically-Coalesced, Stevenson-Rule & Cleavage-Interface
Native timsTOF All-Polarity (+/-) All-24-Adduct Forward MS/MS Spectrum Generator.

Zero-leakage validation on TimNP-CV-500 (500 strictly Murcko-held-out real Enveda timsTOF NPs,
206 enveda-np-examples) using cached Top-25 hard candidates (`cv_v7g_top25_cache.npz`) and
strict Cauchy-Schwarz (cos <= 1.0) 3-mDa coalesced Stein-Scott scoring.
Automatically runs 100% Full Refit (all 275,810 train molecules, 2.44M spectra) upon passing GO-GATE!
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
from torch.utils.data import DataLoader, Dataset

LOOP = Path(__file__).resolve().parent
if str(LOOP) not in sys.path:
    sys.path.insert(0, str(LOOP))

import magma_v2_kit as mk
import train_v4_timsclean as v4t
import v6_phys_kit as kit6
import v9_fwdfrag_kit as kit9

ADDUCTS_LIST = ["UNK"] + list(kit6.ADDUCTS_V4)


class LightFwdData:
    """Zero-fingerprint ultra-light data container."""

    def __init__(self, data_dir: Path):
        t0 = time.time()
        mm = pd.read_parquet(data_dir / "mol_meta.parquet", columns=["smiles", "in_train", "is_np"])
        self.smiles = mm["smiles"].to_numpy()
        self.in_train = mm["in_train"].to_numpy(dtype=np.uint8)
        self.is_np = mm["is_np"].to_numpy(dtype=np.uint8)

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

        self.by_mol_tims = defaultdict(list)
        val_set = set(int(x) for x in tm["timnp_val_mids"])
        tims_sids = np.where(self.spec_is_tims == 1)[0]
        for sid in tims_sids:
            m = int(self.mol_idx[sid])
            if m in val_set:
                self.by_mol_tims[m].append(int(sid))
        print(
            f"[v9-data] Loaded light dataset in {time.time()-t0:.1f}s: "
            f"mols={len(self.in_train):,}, specs={len(self.mol_idx):,}, "
            f"cv_tr={len(self.cv_train_mids):,}, all_tr={len(self.all_tr_mids):,}",
            flush=True,
        )


def _enum_worker(args):
    mid, smi, max_frags = args
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=max_frags, return_masks=True)
    if fi is None or len(fi["mass"]) == 0:
        return mid, None
    return mid, (
        fi["mass"].astype(np.float32),
        fi["cost"].astype(np.float16),
        fi["depth"].astype(np.uint8),
        fi["mask_lo"],
        fi["mask_hi"],
        int(fi["n_atoms"]),
        float(fi["tot_mass"]),
    )


def unpack_compact_finfo(rec, max_atoms: int = 96, max_frags: int = 256):
    if rec is None:
        return (
            np.zeros((1, max_atoms), dtype=np.float32),
            np.zeros((1, 10), dtype=np.float32),
            np.array([100.0], dtype=np.float64),
            0,
        )
    mass_f32, cost_f16, depth_u8, mlo, mhi, na_raw, tot_mass = rec
    fi = {
        "mass": mass_f32.astype(np.float64),
        "cost": cost_f16.astype(np.float32),
        "depth": depth_u8,
        "mask_lo": mlo,
        "mask_hi": mhi,
        "n_atoms": na_raw,
        "tot_mass": tot_mass,
    }
    return kit9.build_frag_tensors_from_finfo(fi, max_atoms=max_atoms, max_frags=max_frags)


def sample_epoch_spectra(
    data: LightFwdData,
    spec_mol: np.ndarray,
    allowed_mols_mask: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Balanced epoch spectra: 50% real timsTOF (NP & neg-enriched) + 50% diverse non-tims."""
    valid_len = (data.spec_ptr[1:] - data.spec_ptr[:-1]) >= 2
    ok = allowed_mols_mask[spec_mol] & valid_len
    is_t = data.spec_is_tims == 1
    is_neg = data.pol < 0
    is_np = data.is_np[spec_mol] == 1

    pools = [
        (np.where(ok & is_t & is_np)[0], int(0.20 * n_samples)),
        (np.where(ok & is_t & is_neg)[0], int(0.15 * n_samples)),
        (np.where(ok & is_t & (~is_neg))[0], int(0.15 * n_samples)),
        (np.where(ok & (~is_t) & is_neg)[0], int(0.175 * n_samples)),
        (np.where(ok & (~is_t) & (~is_neg))[0], n_samples - int(0.675 * n_samples)),
    ]
    chosen = []
    for arr, k in pools:
        if len(arr) == 0 or k <= 0:
            continue
        rep = len(arr) < k
        chosen.append(rng.choice(arr, size=k, replace=rep))
    all_sids = np.concatenate(chosen)
    rng.shuffle(all_sids)
    return all_sids


class FwdFragV9EpochDataset(Dataset):
    def __init__(
        self,
        sids: np.ndarray,
        data: LightFwdData,
        spec_mol: np.ndarray,
        frag_map: dict,
        max_atoms: int = 96,
        max_frags: int = 256,
        tims_drop_prob: float = 0.10,
    ):
        self.sids = sids
        self.data = data
        self.spec_mol = spec_mol
        self.frag_map = frag_map
        self.max_atoms = max_atoms
        self.max_frags = max_frags
        self.tims_drop_prob = tims_drop_prob

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, idx: int):
        sid = int(self.sids[idx])
        mid = int(self.spec_mol[sid])
        rec = self.frag_map.get(mid)
        na_g = min(self.max_atoms, int(rec[5])) if rec is not None else 1
        m_ret, f_feat, f_mass, F_n = unpack_compact_finfo(rec, max_atoms=max(na_g, 1), max_frags=self.max_frags)

        sa, sb = int(self.data.spec_ptr[sid]), int(self.data.spec_ptr[sid + 1])
        mzs = self.data.peak_mz[sa:sb].astype(np.float64)
        its = self.data.peak_int[sa:sb].astype(np.float64)
        prec = float(self.data.prec_mz[sid])
        pol = int(self.data.pol[sid])
        aid = int(self.data.adduct_id[sid])
        ad_str = ADDUCTS_LIST[aid] if aid < len(ADDUCTS_LIST) else "[M+H]+"
        ce_ev = float(self.data.ce_ev[sid])
        ce_kn = float(self.data.ce_known[sid])
        is_t = float(self.data.spec_is_tims[sid])
        if self.tims_drop_prob > 0.0 and np.random.random() < self.tims_drop_prob:
            is_t = 0.5

        _, active = kit9.get_ion_channel_offsets(ad_str, pol)
        if F_n > 0:
            s2b, sir, bmz, U = kit9.build_coalesced_bins(f_mass, ad_str, pol, prec, merge_da=0.003)
            if U > 0:
                tgt_phys, _ = kit9.match_spectrum_to_coalesced_bins(
                    mzs, its, prec, bmz, ppm_tol=15.0, obs_min_rel=0.002
                )
            else:
                tgt_phys = np.empty(0, dtype=np.float32)
        else:
            s2b = np.zeros((1, kit9.N_ION_CH), dtype=np.int32)
            sir = np.zeros((1, kit9.N_ION_CH), dtype=bool)
            bmz = np.empty(0, dtype=np.float64)
            tgt_phys = np.empty(0, dtype=np.float32)
            U = 0

        return {
            "mid": mid,
            "m_ret": m_ret,
            "f_feat": f_feat,
            "F_n": F_n,
            "na": m_ret.shape[1],
            "s2b": s2b,
            "sir": sir,
            "bmz": bmz.astype(np.float32),
            "tgt_phys": tgt_phys,
            "U": U,
            "aid": aid,
            "ce_ev": ce_ev,
            "ce_kn": ce_kn,
            "pol": float(pol),
            "is_tims": is_t,
            "prec": prec,
            "ch_act": active,
        }


def collate_fwd_v9_batch(items: list[dict]) -> dict:
    B = len(items)
    max_k = max(max(it["F_n"] for it in items), 1)
    max_a = max(max(it["na"] for it in items), 1)
    max_u = max(max(it["U"] for it in items), 1)

    m_ret = torch.zeros((B, max_k, max_a), dtype=torch.float32)
    f_feat = torch.zeros((B, max_k, 10), dtype=torch.float32)
    f_val = torch.zeros((B, max_k), dtype=torch.bool)
    s2b = torch.zeros((B, max_k, kit9.N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B, max_k, kit9.N_ION_CH), dtype=torch.bool)
    tgt_phys = torch.zeros((B, max_u), dtype=torch.float32)
    bin_mz = torch.full((B, max_u), 100.0, dtype=torch.float32)
    bin_val = torch.zeros((B, max_u), dtype=torch.bool)

    for i, it in enumerate(items):
        fn = it["F_n"]
        na = it["na"]
        u = it["U"]
        if fn > 0:
            m_ret[i, :fn, :na] = torch.from_numpy(it["m_ret"])
            f_feat[i, :fn] = torch.from_numpy(it["f_feat"])
            f_val[i, :fn] = True
            s2b[i, :fn] = torch.from_numpy(it["s2b"]).long()
            sir[i, :fn] = torch.from_numpy(it["sir"])
        if u > 0:
            tgt_phys[i, :u] = torch.from_numpy(it["tgt_phys"])
            bin_mz[i, :u] = torch.from_numpy(it["bmz"])
            bin_val[i, :u] = True

    return {
        "mids": np.array([it["mid"] for it in items], dtype=np.int64),
        "m_ret": m_ret,
        "f_feat": f_feat,
        "f_val": f_val,
        "s2b": s2b,
        "sir": sir,
        "tgt_phys": tgt_phys,
        "bin_mz": bin_mz,
        "bin_val": bin_val,
        "aid": torch.tensor([it["aid"] for it in items], dtype=torch.long),
        "ce_ev": torch.tensor([it["ce_ev"] for it in items], dtype=torch.float32),
        "ce_kn": torch.tensor([it["ce_kn"] for it in items], dtype=torch.float32),
        "pol": torch.tensor([it["pol"] for it in items], dtype=torch.float32),
        "is_tims": torch.tensor([it["is_tims"] for it in items], dtype=torch.float32),
        "prec": torch.tensor([it["prec"] for it in items], dtype=torch.float32),
        "ch_act": torch.from_numpy(np.stack([it["ch_act"] for it in items], axis=0)),
    }


def _z(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / s if s > 1e-8 else np.zeros_like(a, dtype=np.float64)


@torch.inference_mode()
def evaluate_timnp_v9(
    model: kit9.V9TimsFwdFrag,
    val_mids: np.ndarray,
    val_is_enp: np.ndarray,
    top25_cids: np.ndarray,
    v7g_top25_scores: np.ndarray,
    data: LightFwdData,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    device: torch.device,
    max_frags: int = 256,
    max_mols: int = 0,
) -> dict:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    N = len(val_mids) if max_mols <= 0 else min(len(val_mids), max_mols)
    mrr_c05 = mrr_c75 = mrr_c10 = mrr_bl = 0.0
    t1_c75 = 0.0
    mrr_enp_c75 = mrr_enp_c05 = mrr_enp_bl = 0.0
    mrr_mw300_c75 = mrr_mw300_c10 = 0.0
    mrr_neg_c75 = 0.0
    mrr_v7 = mrr_enp_v7 = 0.0
    mrr_comb = t1_comb = mrr_enp_comb = 0.0
    n_enp = n_mw300 = n_neg = 0
    sw = sl = 0

    for i in range(N):
        im = int(val_mids[i])
        cids = top25_cids[i]
        K = len(cids)
        sids = data.by_mol_tims[im]

        gb = gstore.collate_ids(cids, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            H, a_val, g_mol, adj = model.encode_graphs(gb, edge_drop=0.0)
        A_g = H.shape[1]

        mr_list, ff_list, fm_list, fn_list = [], [], [], []
        for c in cids:
            mr, ff, fm, fn = unpack_compact_finfo(frag_map.get(int(c)), max_atoms=A_g, max_frags=max_frags)
            mr_list.append(mr); ff_list.append(ff); fm_list.append(fm); fn_list.append(fn)
        max_k = max(max(fn_list), 1)
        m_ret_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
        ff_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=device)
        fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
        for ci in range(K):
            fn = fn_list[ci]
            if fn > 0:
                m_ret_t[ci, :fn, :A_g] = torch.from_numpy(mr_list[ci][:, :A_g]).to(device)
                ff_t[ci, :fn] = torch.from_numpy(ff_list[ci]).to(device)
                fv_t[ci, :fn] = True

        cond_groups = defaultdict(list)
        for sid in sids:
            aid = int(data.adduct_id[sid])
            pol = int(data.pol[sid])
            ce_r = round(float(data.ce_ev[sid]) / 5.0) * 5.0
            ck = int(data.ce_known[sid])
            prec_r = round(float(data.prec_mz[sid]), 1)
            cond_groups[(aid, ce_r, ck, pol, prec_r)].append(int(sid))

        sc_c05 = np.zeros(K, dtype=np.float64)
        sc_c75 = np.zeros(K, dtype=np.float64)
        sc_c10 = np.zeros(K, dtype=np.float64)
        sc_bl = np.zeros(K, dtype=np.float64)
        sc_neg = np.zeros(K, dtype=np.float64)
        n_specs_tot = 0
        n_specs_neg = 0

        for (aid, ce_r, ck, pol, prec_r), g_sids in cond_groups.items():
            ad_str = ADDUCTS_LIST[aid] if aid < len(ADDUCTS_LIST) else "[M+H]+"
            _, ch_act = kit9.get_ion_channel_offsets(ad_str, pol)
            c_aid = torch.full((K,), aid, dtype=torch.long, device=device)
            c_ce = torch.full((K,), float(ce_r), dtype=torch.float32, device=device)
            c_ck = torch.full((K,), float(ck), dtype=torch.float32, device=device)
            c_pol = torch.full((K,), float(pol), dtype=torch.float32, device=device)
            c_tims = torch.ones((K,), dtype=torch.float32, device=device)
            c_prec = torch.full((K,), float(prec_r), dtype=torch.float32, device=device)
            c_act = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                cond = model.encode_condition(c_aid, c_ce, c_ck, c_pol, c_tims, c_prec)
                pred_sq = model.predict_from_graph_tokens(H, a_val, g_mol, adj, m_ret_t, ff_t, fv_t, cond, c_act)
            pred_np = pred_sq.float().cpu().numpy()

            for sid in g_sids:
                sa, sb = int(data.spec_ptr[sid]), int(data.spec_ptr[sid + 1])
                mzs = data.peak_mz[sa:sb].astype(np.float64)
                its = data.peak_int[sa:sb].astype(np.float64)
                prec = float(data.prec_mz[sid])
                for ci in range(K):
                    if fn_list[ci] == 0:
                        continue
                    c05, c75, c10, es = kit9.score_forward_multi_metric(
                        mzs, its, prec, pol, ad_str, fm_list[ci], pred_np[ci, :fn_list[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    sc_c05[ci] += c05
                    sc_c75[ci] += c75
                    sc_c10[ci] += c10
                    sc_bl[ci] += 0.75 * c75 + 0.25 * es
                    if pol < 0:
                        sc_neg[ci] += c75
                n_specs_tot += 1
                if pol < 0:
                    n_specs_neg += 1

        sc_c05 /= max(1, n_specs_tot)
        sc_c75 /= max(1, n_specs_tot)
        sc_c10 /= max(1, n_specs_tot)
        sc_bl /= max(1, n_specs_tot)
        sc_v7 = v7g_top25_scores[i].astype(np.float64)
        sc_comb = _z(sc_v7) + 0.30 * _z(sc_c75)

        pos_true = np.where(cids == im)[0]
        if len(pos_true) == 0:
            if val_is_enp[i]:
                n_enp += 1
            continue
        ti = int(pos_true[0])
        is_enp = bool(val_is_enp[i])
        if is_enp:
            n_enp += 1
        rec_t = frag_map.get(im)
        is_mw300 = (rec_t is not None) and (float(rec_t[6]) < 300.0)
        if is_mw300:
            n_mw300 += 1

        def _rr(arr):
            rk = 1 + int(np.sum(arr > arr[ti]))
            return (1.0 / rk if rk <= 25 else 0.0), rk

        r05, _ = _rr(sc_c05)
        r75, rk75 = _rr(sc_c75)
        r10, _ = _rr(sc_c10)
        rbl, _ = _rr(sc_bl)
        rv, rkv = _rr(sc_v7)
        rc, rkc = _rr(sc_comb)

        mrr_c05 += r05; mrr_c75 += r75; mrr_c10 += r10; mrr_bl += rbl
        t1_c75 += int(rk75 == 1)
        mrr_v7 += rv
        mrr_comb += rc; t1_comb += int(rkc == 1)
        if is_enp:
            mrr_enp_c75 += r75; mrr_enp_c05 += r05; mrr_enp_bl += rbl
            mrr_enp_v7 += rv; mrr_enp_comb += rc
        if is_mw300:
            mrr_mw300_c75 += r75; mrr_mw300_c10 += r10
        if rkc == 1 and rkv > 1:
            sw += 1
        elif rkv == 1 and rkc > 1:
            sl += 1
        if n_specs_neg > 0:
            rn, _ = _rr(sc_neg / n_specs_neg)
            mrr_neg_c75 += rn
            n_neg += 1

    n_e = max(1, n_enp)
    n_m = max(1, n_mw300)
    p75 = mrr_c75 / N
    pe75 = mrr_enp_c75 / n_e
    cm = mrr_comb / N
    ce = mrr_enp_comb / n_e
    sel = 0.35 * p75 + 0.25 * pe75 + 0.25 * cm + 0.15 * ce
    return {
        "pure_c75_mrr25": round(p75, 5),
        "pure_c75_top1": round(t1_c75 / N, 4),
        "pure_c05_mrr25": round(mrr_c05 / N, 5),
        "pure_c10_mrr25": round(mrr_c10 / N, 5),
        "pure_bl75_mrr25": round(mrr_bl / N, 5),
        "pure_enp206_c75": round(pe75, 5),
        "pure_enp206_c05": round(mrr_enp_c05 / n_e, 5),
        "pure_enp206_bl75": round(mrr_enp_bl / n_e, 5),
        "pure_mw300_c75": round(mrr_mw300_c75 / n_m, 5),
        "pure_mw300_c10": round(mrr_mw300_c10 / n_m, 5),
        "n_mw300": int(n_mw300),
        "pure_neg_c75": round(mrr_neg_c75 / max(1, n_neg), 5),
        "n_neg_mols": int(n_neg),
        "ref_v7g_mrr25": round(mrr_v7 / N, 5),
        "ref_v7g_enp206": round(mrr_enp_v7 / n_e, 5),
        "comb_v7g_c75_mrr25": round(cm, 5),
        "comb_v7g_c75_top1": round(t1_comb / N, 4),
        "comb_v7g_c75_enp206": round(ce, 5),
        "r1_flips": f"{sw}W/{sl}L",
        "sel_score": round(sel, 5),
    }


def run_stage(
    stage_name: str,
    data: LightFwdData,
    spec_mol: np.ndarray,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    allowed_mids: np.ndarray,
    val_cache: dict | None,
    device: torch.device,
    epochs: int,
    epoch_samples: int,
    batch_size: int,
    lr: float,
    out_dir: Path,
    save_name: str,
    dry_run: bool = False,
) -> tuple[dict | None, int]:
    model = kit9.V9TimsFwdFrag().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{stage_name}] V9TimsFwdFrag params = {n_params/1e6:.3f}M | allowed_mols={len(allowed_mids):,} | epochs={epochs}", flush=True)

    allowed_mask = np.zeros(len(data.in_train), dtype=bool)
    allowed_mask[allowed_mids] = True

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_sel = -1.0
    best_metrics = None
    best_ep = epochs
    rng = np.random.default_rng(20271201 if stage_name == "CV" else 20271202)
    n_workers = 0 if dry_run else min(6, os.cpu_count() or 2)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        if ep == 1:
            ep_lr = lr * 0.5
        else:
            prog = (ep - 1) / max(1, epochs - 1)
            ep_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = ep_lr

        sids = sample_epoch_spectra(data, spec_mol, allowed_mask, epoch_samples, rng)
        ds = FwdFragV9EpochDataset(sids, data, spec_mol, frag_map, tims_drop_prob=0.10)
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=n_workers,
            collate_fn=collate_fwd_v9_batch, pin_memory=(device.type == "cuda"),
        )

        tot_l = tot_c05 = tot_c10 = tot_e = 0.0
        n_b = 0
        for batch in dl:
            gb = gstore.collate_ids(batch["mids"], device)
            m_ret = batch["m_ret"].to(device, non_blocking=True)
            f_feat = batch["f_feat"].to(device, non_blocking=True)
            f_val = batch["f_val"].to(device, non_blocking=True)
            s2b = batch["s2b"].to(device, non_blocking=True)
            sir = batch["sir"].to(device, non_blocking=True)
            tgt_phys = batch["tgt_phys"].to(device, non_blocking=True)
            bin_mz = batch["bin_mz"].to(device, non_blocking=True)
            bin_val = batch["bin_val"].to(device, non_blocking=True)
            aid = batch["aid"].to(device, non_blocking=True)
            ce_ev = batch["ce_ev"].to(device, non_blocking=True)
            ce_kn = batch["ce_kn"].to(device, non_blocking=True)
            pol = batch["pol"].to(device, non_blocking=True)
            is_tims = batch["is_tims"].to(device, non_blocking=True)
            prec = batch["prec"].to(device, non_blocking=True)
            ch_act = batch["ch_act"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                pred = model(gb, m_ret, f_feat, f_val, aid, ce_ev, ce_kn, pol, is_tims, prec, ch_act, edge_drop=0.05)
            loss, lc05, lc10, le = kit9.coalesced_spectral_loss(pred, sir, s2b, tgt_phys, bin_mz, bin_val)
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

            tot_l += float(loss.item())
            tot_c05 += float(lc05.item())
            tot_c10 += float(lc10.item())
            tot_e += float(le.item())
            n_b += 1
            if dry_run and n_b >= 2:
                break

        log_d = {
            "epoch": ep,
            "loss": round(tot_l / max(1, n_b), 4),
            "c05_l": round(tot_c05 / max(1, n_b), 4),
            "c10_l": round(tot_c10 / max(1, n_b), 4),
            "ent_l": round(tot_e / max(1, n_b), 4),
            "lr": round(ep_lr, 6),
            "secs": round(time.time() - t0, 1),
        }

        if val_cache is not None and (dry_run or (ep >= 4 and ep % 2 == 0) or ep == epochs):
            ev_t0 = time.time()
            ev_m = evaluate_timnp_v9(
                model,
                val_cache["val_mids"],
                val_cache["val_is_enp"],
                val_cache["top25_cids"],
                val_cache["v7g_scores"],
                data, gstore, frag_map, device,
                max_mols=10 if dry_run else 0,
            )
            ev_m["eval_s"] = round(time.time() - ev_t0, 1)
            log_d.update(ev_m)
            if ev_m["sel_score"] > best_sel:
                best_sel = ev_m["sel_score"]
                best_metrics = dict(ev_m, epoch=ep)
                best_ep = ep
                sd_fp16 = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
                torch.save({"cfg": model.cfg, "state_dict": sd_fp16, "epoch": ep, "val": best_metrics}, out_dir / save_name)

        print(f"[{stage_name}-V9_FwdFrag] {json.dumps(log_d)}", flush=True)

    if val_cache is None:
        sd_fp16 = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
        torch.save({"cfg": model.cfg, "state_dict": sd_fp16, "epoch": epochs, "val": None}, out_dir / save_name)
        print(f"[{stage_name}-V9_FwdFrag] Saved {out_dir / save_name}", flush=True)
    return best_metrics, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--top25_cache", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--cv_epochs", type=int, default=20)
    ap.add_argument("--full_epochs", type=int, default=20)
    ap.add_argument("--epoch_samples", type=int, default=104000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    print(f"[V9-TIMS-FwdFrag-Coalesced] device={device}, dry_run={args.dry_run}", flush=True)

    data = LightFwdData(args.data_dir)
    gstore = v4t.GraphInRamStore(args.data_dir / "mol_graphs_715k.npz")
    mol_smiles = data.smiles
    spec_mol = data.mol_idx

    cache = np.load(args.top25_cache, allow_pickle=True)
    val_cache = {
        "val_mids": cache["val_mids"],
        "val_is_enp": cache["val_is_enp"],
        "top25_cids": cache["top25_cids"],
        "v7g_scores": cache["top25_v7_scores"],
    }

    t0 = time.time()
    if args.dry_run:
        mids_need = sorted(set(int(m) for m in data.cv_train_mids[:1000]) | set(int(c) for c in val_cache["top25_cids"][:10].reshape(-1)))
        n_proc = 4
    else:
        mids_need = sorted(set(int(m) for m in data.all_tr_mids) | set(int(c) for c in val_cache["top25_cids"].reshape(-1)))
        n_proc = min(12, os.cpu_count() or 4)
    with mp.Pool(n_proc) as pool:
        frag_map = dict(pool.map(_enum_worker, [(m, str(mol_smiles[m]), 256) for m in mids_need], chunksize=128))
    print(f"[V9-TIMS-FwdFrag] Enumerated MAGMa v2 compact subgraphs for {len(frag_map):,} mols in {time.time()-t0:.1f}s", flush=True)

    cv_mids = data.cv_train_mids[:1000] if args.dry_run else data.cv_train_mids
    best_cv, best_ep = run_stage(
        "CV", data, spec_mol, gstore, frag_map, cv_mids, val_cache, device,
        epochs=1 if args.dry_run else args.cv_epochs,
        epoch_samples=512 if args.dry_run else args.epoch_samples,
        batch_size=32 if args.dry_run else args.batch_size,
        lr=args.lr,
        out_dir=args.out_dir,
        save_name="best_validation_v9_fwdfrag.pt",
        dry_run=args.dry_run,
    )
    print(f"[CV-V9_FwdFrag SUMMARY] {json.dumps(best_cv)}", flush=True)

    # Strict GO-GATE against V8 baseline (V8 uncoalesced pure=0.708, comb=0.7716)
    passed = args.dry_run or (float(best_cv["pure_c75_mrr25"]) >= 0.720) or (float(best_cv["comb_v7g_c75_mrr25"]) >= 0.772)
    print(
        f"[GO-GATE-V9-FWDFRAG] pure_c75={best_cv['pure_c75_mrr25']} | enp206={best_cv['pure_enp206_c75']} | "
        f"mw300={best_cv['pure_mw300_c75']} | comb={best_cv['comb_v7g_c75_mrr25']} (enp={best_cv['comb_v7g_c75_enp206']}) "
        f"-> {'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    if not passed:
        sys.exit(0)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    full_eps = 1 if args.dry_run else min(args.full_epochs, max(18, best_ep + 2))
    full_mids = data.all_tr_mids[:1000] if args.dry_run else data.all_tr_mids
    run_stage(
        "FULL", data, spec_mol, gstore, frag_map, full_mids, None, device,
        epochs=full_eps,
        epoch_samples=512 if args.dry_run else args.epoch_samples,
        batch_size=32 if args.dry_run else args.batch_size,
        lr=args.lr,
        out_dir=args.out_dir,
        save_name="final_v9_fwdfrag.pt",
        dry_run=args.dry_run,
    )

    for fn in ["best_validation_v9_fwdfrag.pt", "final_v9_fwdfrag.pt"]:
        ck = torch.load(args.out_dir / fn, map_location="cpu", weights_only=False)
        m_chk = kit9.V9TimsFwdFrag(ck["cfg"])
        m_chk.load_state_dict(ck["state_dict"], strict=True)
        print(f"[VERIFY] {fn} strict=True OK! ({(args.out_dir/fn).stat().st_size/1e6:.2f} MB, ep={ck['epoch']})", flush=True)


if __name__ == "__main__":
    main()
