#!/usr/bin/env python3
"""Train V10-TIMS-FwdFrag-GPS-Rearrange: Hybrid GPS Graph Transformer + 14-Channel
Per-Fragment Atom-Gated Rearrangement Native timsTOF Forward MS/MS Spectrum Generator.

Zero-leakage validation on TimNP-CV-500 (500 strictly Murcko-held-out real Enveda timsTOF NPs,
206 enveda-np-examples), measuring BOTH standalone V10_CV AND zero-leakage V9_CV + V10_CV ensemble!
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
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

LOOP = Path(__file__).resolve().parent
if str(LOOP) not in sys.path:
    sys.path.insert(0, str(LOOP))

import magma_v2_kit as mk
import train_v4_timsclean as v4t
import v6_phys_kit as kit6
import v10_fwdfrag_kit as kit10

ADDUCTS_LIST = ["UNK"] + list(kit6.ADDUCTS_V4)


class LightFwdData:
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
        mask_val = (self.spec_is_tims == 1) & np.isin(self.mol_idx, list(val_set))
        for sid in np.flatnonzero(mask_val):
            self.by_mol_tims[int(self.mol_idx[sid])].append(int(sid))
        print(
            f"[v10-data] Loaded in {time.time()-t0:.1f}s: mols={len(self.in_train):,}, "
            f"specs={len(self.mol_idx):,}, cv_tr={len(self.cv_train_mids):,}, all_tr={len(self.all_tr_mids):,}",
            flush=True,
        )


def _enum_worker_v10(args):
    mid, smi, max_frags = args
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=max_frags - 1, return_masks=True)
    if fi is None or len(fi["mass"]) == 0:
        return mid, None
    mol = Chem.MolFromSmiles(smi)
    na = int(fi["n_atoms"])
    if mol is not None:
        el = np.array([kit6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:na], dtype=np.uint8)
    else:
        el = np.zeros(na, dtype=np.uint8)
    return mid, (
        fi["mass"].astype(np.float32),
        fi["cost"].astype(np.float16),
        fi["depth"].astype(np.uint8),
        fi["mask_lo"],
        fi["mask_hi"],
        na,
        float(fi["tot_mass"]),
        el,
    )


def unpack_compact_finfo_v10(rec, max_atoms: int = 96, max_frags: int = 256):
    if rec is None:
        return (
            np.zeros((1, max_atoms), dtype=np.float32),
            np.zeros((1, 11), dtype=np.float32),
            np.array([100.0], dtype=np.float64),
            np.zeros(1, dtype=np.uint8),
            0,
        )
    mass_f32, cost_f16, depth_u8, mlo, mhi, na_raw, tot_mass, el = rec
    fi = {
        "mass": mass_f32.astype(np.float64),
        "cost": cost_f16.astype(np.float32),
        "depth": depth_u8,
        "mask_lo": mlo,
        "mask_hi": mhi,
        "n_atoms": na_raw,
        "tot_mass": tot_mass,
    }
    mr, ff, fm, fn = kit10.build_frag_tensors_v10(fi, max_atoms=max_atoms, max_frags=max_frags)
    return mr, ff, fm, el, fn


def sample_epoch_spectra(
    data: LightFwdData,
    spec_mol: np.ndarray,
    allowed_mols_mask: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    valid_len = (data.spec_ptr[1:] - data.spec_ptr[:-1]) >= 2
    ok = allowed_mols_mask[spec_mol] & valid_len
    is_t = data.spec_is_tims == 1
    is_neg = data.pol < 0
    is_np = data.is_np[spec_mol] == 1

    pools = [
        (np.where(ok & is_t & is_np)[0], int(0.22 * n_samples)),
        (np.where(ok & is_t & is_neg)[0], int(0.16 * n_samples)),
        (np.where(ok & is_t & (~is_neg))[0], int(0.14 * n_samples)),
        (np.where(ok & (~is_t) & is_neg)[0], int(0.17 * n_samples)),
        (np.where(ok & (~is_t) & (~is_neg))[0], n_samples - int(0.69 * n_samples)),
    ]
    chosen = []
    for arr, k in pools:
        if len(arr) == 0 or k <= 0:
            continue
        chosen.append(rng.choice(arr, size=k, replace=(len(arr) < k)))
    all_sids = np.concatenate(chosen)
    rng.shuffle(all_sids)
    return all_sids


class FwdFragV10EpochDataset(Dataset):
    def __init__(self, sids, data, spec_mol, frag_map, max_atoms=96, max_frags=256, tims_drop_prob=0.10):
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
        m_ret, f_feat, f_mass, el, F_n = unpack_compact_finfo_v10(rec, max_atoms=max(na_g, 1), max_frags=self.max_frags)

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

        _, active = kit10.get_ion_channel_offsets_v10(ad_str, pol)
        if F_n > 0:
            fgate, _ = kit10.compute_frag_channel_gate(m_ret, el, active)
            s2b, sir, bmz, U = kit10.build_coalesced_bins_v10(f_mass, fgate, ad_str, pol, prec, merge_da=0.003)
            if U > 0:
                tgt_phys, _ = kit10.match_spectrum_to_coalesced_bins(
                    mzs, its, prec, bmz, ppm_tol=15.0, obs_min_rel=0.002
                )
            else:
                tgt_phys = np.empty(0, dtype=np.float32)
        else:
            s2b = np.zeros((1, kit10.N_ION_CH), dtype=np.int32)
            sir = np.zeros((1, kit10.N_ION_CH), dtype=bool)
            bmz = np.empty(0, dtype=np.float64)
            tgt_phys = np.empty(0, dtype=np.float32)
            U = 0

        return {
            "mid": mid, "m_ret": m_ret, "f_feat": f_feat, "F_n": F_n, "na": m_ret.shape[1],
            "s2b": s2b, "sir": sir, "bmz": bmz.astype(np.float32), "tgt_phys": tgt_phys, "U": U,
            "aid": aid, "ce_ev": ce_ev, "ce_kn": ce_kn, "pol": float(pol), "is_tims": is_t,
            "prec": prec, "ch_act": active,
        }


def collate_fwd_v10_batch(items: list[dict]) -> dict:
    B = len(items)
    max_k = max(max(it["F_n"] for it in items), 1)
    max_a = max(max(it["na"] for it in items), 1)
    max_u = max(max(it["U"] for it in items), 1)

    m_ret = torch.zeros((B, max_k, max_a), dtype=torch.float32)
    f_feat = torch.zeros((B, max_k, 11), dtype=torch.float32)
    f_val = torch.zeros((B, max_k), dtype=torch.bool)
    s2b = torch.zeros((B, max_k, kit10.N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B, max_k, kit10.N_ION_CH), dtype=torch.bool)
    tgt_phys = torch.zeros((B, max_u), dtype=torch.float32)
    bin_mz = torch.full((B, max_u), 100.0, dtype=torch.float32)
    bin_val = torch.zeros((B, max_u), dtype=torch.bool)

    for i, it in enumerate(items):
        fn, na, u = it["F_n"], it["na"], it["U"]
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
        "m_ret": m_ret, "f_feat": f_feat, "f_val": f_val,
        "s2b": s2b, "sir": sir, "tgt_phys": tgt_phys, "bin_mz": bin_mz, "bin_val": bin_val,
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
def evaluate_timnp_v10(
    model: kit10.V10TimsFwdFragGPS,
    val_mids: np.ndarray,
    val_is_enp: np.ndarray,
    top25_cids: np.ndarray,
    v7g_top25_scores: np.ndarray,
    v9_cv_scores: np.ndarray | None,
    data: LightFwdData,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    device: torch.device,
    max_frags: int = 256,
    max_mols: int = 0,
) -> tuple[dict, np.ndarray]:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    N = len(val_mids) if max_mols <= 0 else min(len(val_mids), max_mols)
    mrr_c75 = t1_c75 = mrr_bl = 0.0
    mrr_enp_c75 = mrr_mw300_c75 = mrr_neg_c75 = 0.0
    mrr_comb = mrr_ens910 = mrr_ens910_enp = mrr_v9_ref = 0.0
    n_enp = n_mw300 = n_neg = 0
    scores_mat = np.zeros((N, top25_cids.shape[1]), dtype=np.float32)

    for i in range(N):
        im = int(val_mids[i])
        cids = top25_cids[i]
        K = len(cids)
        sids = data.by_mol_tims[im]

        gb = gstore.collate_ids(cids, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            H, a_val, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)
        A_g = H.shape[1]

        mr_list, ff_list, fm_list, el_list, fn_list = [], [], [], [], []
        for c in cids:
            mr, ff, fm, el, fn = unpack_compact_finfo_v10(frag_map.get(int(c)), max_atoms=A_g, max_frags=max_frags)
            mr_list.append(mr); ff_list.append(ff); fm_list.append(fm); el_list.append(el); fn_list.append(fn)
        max_k = max(max(fn_list), 1)
        m_ret_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
        ff_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
        fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
        for ci in range(K):
            fn = fn_list[ci]
            if fn > 0:
                m_ret_t[ci, :fn, :A_g] = torch.from_numpy(mr_list[ci][:, :A_g]).to(device)
                ff_t[ci, :fn] = torch.from_numpy(ff_list[ci]).to(device)
                fv_t[ci, :fn] = True

        cond_groups = defaultdict(list)
        for sid in sids:
            aid = int(data.adduct_id[sid]); pol = int(data.pol[sid])
            ce_r = round(float(data.ce_ev[sid]) / 5.0) * 5.0
            ck = int(data.ce_known[sid]); prec_r = round(float(data.prec_mz[sid]), 1)
            cond_groups[(aid, ce_r, ck, pol, prec_r)].append(int(sid))

        sc_c75 = np.zeros(K, dtype=np.float64)
        sc_bl = np.zeros(K, dtype=np.float64)
        sc_neg = np.zeros(K, dtype=np.float64)
        n_specs_tot = n_specs_neg = 0

        for (aid, ce_r, ck, pol, prec_r), g_sids in cond_groups.items():
            ad_str = ADDUCTS_LIST[aid] if aid < len(ADDUCTS_LIST) else "[M+H]+"
            _, ch_act = kit10.get_ion_channel_offsets_v10(ad_str, pol)
            c_act = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                cond = model.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(ck), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol), dtype=torch.float32, device=device),
                    torch.ones((K,), dtype=torch.float32, device=device),
                    torch.full((K,), float(prec_r), dtype=torch.float32, device=device),
                )
                pred_sq = model.predict_from_graph_tokens(H, a_val, g_mol, adj, atom_elem, m_ret_t, ff_t, fv_t, cond, c_act)
            pred_np = pred_sq.float().cpu().numpy()
            fg_list = [kit10.compute_frag_channel_gate(mr_list[ci], el_list[ci], ch_act)[0] if fn_list[ci] > 0 else None for ci in range(K)]

            for sid in g_sids:
                sa, sb = int(data.spec_ptr[sid]), int(data.spec_ptr[sid + 1])
                mzs = data.peak_mz[sa:sb].astype(np.float64)
                its = data.peak_int[sa:sb].astype(np.float64)
                prec = float(data.prec_mz[sid])
                for ci in range(K):
                    if fn_list[ci] == 0:
                        continue
                    _, c75, _, es = kit10.score_forward_v10_multi_metric(
                        mzs, its, prec, pol, ad_str, fm_list[ci], fg_list[ci], pred_np[ci, :fn_list[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    sc_c75[ci] += c75
                    sc_bl[ci] += 0.75 * c75 + 0.25 * es
                    if pol < 0:
                        sc_neg[ci] += c75
                n_specs_tot += 1
                if pol < 0:
                    n_specs_neg += 1

        sc_c75 /= max(1, n_specs_tot)
        sc_bl /= max(1, n_specs_tot)
        scores_mat[i] = sc_c75.astype(np.float32)

        pos_true = np.where(cids == im)[0]
        if len(pos_true) == 0:
            if val_is_enp[i]: n_enp += 1
            continue
        ti = int(pos_true[0])
        is_enp = bool(val_is_enp[i])
        if is_enp: n_enp += 1
        rec_t = frag_map.get(im)
        is_mw300 = (rec_t is not None) and (float(rec_t[6]) < 300.0)
        if is_mw300: n_mw300 += 1

        def _rr(arr):
            rk = 1 + int(np.sum(arr > arr[ti]))
            return (1.0 / rk if rk <= 25 else 0.0), rk

        r75, rk75 = _rr(sc_c75)
        rbl, _ = _rr(sc_bl)
        rcomb, _ = _rr(_z(v7g_top25_scores[i].astype(np.float64)) + 0.35 * _z(sc_c75))
        mrr_c75 += r75; t1_c75 += (1.0 if rk75 == 1 else 0.0); mrr_bl += rbl; mrr_comb += rcomb
        if is_enp: mrr_enp_c75 += r75
        if is_mw300: mrr_mw300_c75 += r75
        if n_specs_neg > 0:
            n_neg += 1
            rneg, _ = _rr(sc_neg / n_specs_neg)
            mrr_neg_c75 += rneg
        if v9_cv_scores is not None:
            sv9 = v9_cv_scores[i].astype(np.float64)
            rv9, _ = _rr(sv9)
            rens, _ = _rr(0.50 * _z(sv9) + 0.50 * _z(sc_c75))
            mrr_v9_ref += rv9; mrr_ens910 += rens
            if is_enp: mrr_ens910_enp += rens

    mrr_c75 /= max(1, N); t1_c75 /= max(1, N); mrr_bl /= max(1, N); mrr_comb /= max(1, N)
    mrr_enp_c75 /= max(1, n_enp); mrr_mw300_c75 /= max(1, n_mw300); mrr_neg_c75 /= max(1, n_neg)
    res = {
        "pure_c75_mrr25": round(mrr_c75, 5),
        "pure_c75_top1": round(t1_c75, 4),
        "pure_bl_mrr25": round(mrr_bl, 5),
        "pure_enp206_c75": round(mrr_enp_c75, 5),
        "pure_mw300_c75": round(mrr_mw300_c75, 5),
        "pure_neg_c75": round(mrr_neg_c75, 5),
        "comb_v7g_c75": round(mrr_comb, 5),
    }
    if v9_cv_scores is not None:
        res["v9_ref_mrr25"] = round(mrr_v9_ref / max(1, N), 5)
        res["ens_v9_v10_mrr25"] = round(mrr_ens910 / max(1, N), 5)
        res["ens_v9_v10_enp206"] = round(mrr_ens910_enp / max(1, n_enp), 5)
        res["sel_score"] = round(0.50 * mrr_c75 + 0.50 * (mrr_ens910 / max(1, N)), 5)
    else:
        res["sel_score"] = round(0.60 * mrr_c75 + 0.40 * mrr_enp_c75, 5)
    return res, scores_mat


def run_stage(
    stage_name: str,
    data: LightFwdData,
    spec_mol: np.ndarray,
    gstore: v4t.GraphInRamStore,
    frag_map: dict,
    train_mids: np.ndarray,
    val_cache: dict | None,
    device: torch.device,
    epochs: int,
    epoch_samples: int,
    batch_size: int,
    lr: float,
    out_dir: Path,
    save_name: str,
    dry_run: bool = False,
):
    model = kit10.V10TimsFwdFragGPS({
        "d_model": 384, "gnn_layers": 6, "comp_layers": 4, "n_heads": 8, "dropout": 0.10,
    }).to(device)
    print(f"[{stage_name}-V10_GPS] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M, epochs={epochs}, bs={batch_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    allowed_mask = np.zeros(len(data.in_train), dtype=bool)
    allowed_mask[train_mids] = True
    rng = np.random.default_rng(20261202 if stage_name == "CV" else 20261299)
    n_workers = 0 if dry_run else min(8, os.cpu_count() or 2)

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

        sids = sample_epoch_spectra(data, spec_mol, allowed_mask, epoch_samples, rng)
        ds = FwdFragV10EpochDataset(sids, data, spec_mol, frag_map, tims_drop_prob=0.10)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=n_workers,
                        collate_fn=collate_fwd_v10_batch, pin_memory=(device.type == "cuda"))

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
            loss, lc05, lc10, le = kit10.coalesced_spectral_loss_v10(pred, sir, s2b, tgt_phys, bin_mz, bin_val)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            tot_l += float(loss.item()); tot_c05 += float(lc05.item()); tot_c10 += float(lc10.item()); tot_e += float(le.item())
            n_b += 1
            if dry_run and n_b >= 2:
                break

        log_d = {
            "epoch": ep, "loss": round(tot_l / max(1, n_b), 4),
            "c05_l": round(tot_c05 / max(1, n_b), 4), "c10_l": round(tot_c10 / max(1, n_b), 4),
            "ent_l": round(tot_e / max(1, n_b), 4), "lr": round(ep_lr, 6), "secs": round(time.time() - t0, 1),
        }

        if val_cache is not None and (dry_run or (ep >= 4 and ep % 2 == 0) or ep == epochs):
            ev_t0 = time.time()
            ev_m, sc_mat = evaluate_timnp_v10(
                model, val_cache["val_mids"], val_cache["val_is_enp"],
                val_cache["top25_cids"], val_cache["v7g_scores"], val_cache.get("v9_scores"),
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
                    np.savez_compressed(out_dir / "v10_cv500_scores.npz", v10_c75=sc_mat)

        if val_cache is None and (dry_run or ep % 4 == 0 or ep == epochs):
            sd_fp16 = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
            torch.save({"cfg": model.cfg, "state_dict": sd_fp16, "epoch": ep, "val": None}, out_dir / save_name)
            log_d["saved"] = True

        print(f"[{stage_name}-V10_GPS] {json.dumps(log_d)}", flush=True)

    return best_metrics, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--top25_cache", type=Path, required=True)
    ap.add_argument("--v9_cv_scores", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--cv_epochs", type=int, default=22)
    ap.add_argument("--full_epochs", type=int, default=22)
    ap.add_argument("--epoch_samples", type=int, default=104000)
    ap.add_argument("--batch_size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--skip_cv", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    print(f"[V10-TIMS-FwdFrag-GPS-Rearrange] device={device}, dry_run={args.dry_run}", flush=True)

    data = LightFwdData(args.data_dir)
    gstore = v4t.GraphInRamStore(args.data_dir / "mol_graphs_715k.npz")
    mol_smiles = data.smiles
    spec_mol = data.mol_idx

    cache = np.load(args.top25_cache, allow_pickle=True)
    v9_sc = None
    if args.v9_cv_scores is not None and args.v9_cv_scores.is_file():
        v9_sc = np.load(args.v9_cv_scores)["v9_c75"]
        print(f"[v10-data] Loaded zero-leakage V9_CV reference scores: {v9_sc.shape}", flush=True)
    val_cache = {
        "val_mids": cache["val_mids"],
        "val_is_enp": cache["val_is_enp"],
        "top25_cids": cache["top25_cids"],
        "v7g_scores": cache["top25_v7_scores"],
        "v9_scores": v9_sc,
    }

    t0 = time.time()
    if args.dry_run:
        mids_need = sorted(set(int(m) for m in data.cv_train_mids[:600]) | set(int(c) for c in val_cache["top25_cids"][:8].reshape(-1)))
        n_proc = 4
    else:
        mids_need = sorted(set(int(m) for m in data.all_tr_mids) | set(int(c) for c in val_cache["top25_cids"].reshape(-1)))
        n_proc = min(12, os.cpu_count() or 4)
    with mp.Pool(n_proc) as pool:
        frag_map = dict(pool.map(_enum_worker_v10, [(m, str(mol_smiles[m]), 256) for m in mids_need], chunksize=128))
    print(f"[V10-GPS] Enumerated {len(frag_map):,} mols with atom-elem arrays in {time.time()-t0:.1f}s", flush=True)

    if args.skip_cv:
        best_ep = args.full_epochs
        print("[V10-GPS] --skip_cv set: jumping directly to Stage 2 FULL refit", flush=True)
    else:
        cv_mids = data.cv_train_mids[:600] if args.dry_run else data.cv_train_mids
        best_cv, best_ep = run_stage(
            "CV", data, spec_mol, gstore, frag_map, cv_mids, val_cache, device,
            epochs=1 if args.dry_run else args.cv_epochs,
            epoch_samples=256 if args.dry_run else args.epoch_samples,
            batch_size=32 if args.dry_run else args.batch_size,
            lr=args.lr, out_dir=args.out_dir, save_name="best_validation_v10_fwdfrag.pt", dry_run=args.dry_run,
        )
        print(f"[CV-V10_GPS SUMMARY] {json.dumps(best_cv)}", flush=True)

        # Strict GO-GATE vs V9_CV (0.81553): pass if V10 standalone >= 0.805 OR V9+V10 ensemble >= 0.8190 (+0.0035!)
        ens_mrr = float(best_cv.get("ens_v9_v10_mrr25", 0.0))
        pure_mrr = float(best_cv.get("pure_c75_mrr25", 0.0))
        passed = args.dry_run or (pure_mrr >= 0.805) or (ens_mrr >= 0.8190)
        print(f"[GO-GATE-V10-GPS] pure={pure_mrr:.5f} | ens_v9_v10={ens_mrr:.5f} (V9_ref=0.81553) -> {'PASS' if passed else 'FAIL'}", flush=True)
        if not passed:
            sys.exit(0)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    full_eps = 1 if args.dry_run else min(args.full_epochs, max(20, best_ep + 2))
    full_mids = data.all_tr_mids[:600] if args.dry_run else data.all_tr_mids
    run_stage(
        "FULL", data, spec_mol, gstore, frag_map, full_mids, None, device,
        epochs=full_eps,
        epoch_samples=256 if args.dry_run else args.epoch_samples,
        batch_size=32 if args.dry_run else args.batch_size,
        lr=args.lr, out_dir=args.out_dir, save_name="final_v10_fwdfrag.pt", dry_run=args.dry_run,
    )

    check_fns = ["final_v10_fwdfrag.pt"] if args.skip_cv else ["best_validation_v10_fwdfrag.pt", "final_v10_fwdfrag.pt"]
    for fn in check_fns:
        ck = torch.load(args.out_dir / fn, map_location="cpu", weights_only=False)
        m_chk = kit10.V10TimsFwdFragGPS(ck["cfg"])
        m_chk.load_state_dict(ck["state_dict"], strict=True)
        print(f"[VERIFY] {fn} strict=True OK! ({(args.out_dir/fn).stat().st_size/1e6:.2f} MB, ep={ck['epoch']})", flush=True)


if __name__ == "__main__":
    main()
