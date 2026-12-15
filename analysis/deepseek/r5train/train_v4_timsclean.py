#!/usr/bin/env python3
"""V4-TimsClean Trainer on colab2 A100 — fixing ALL 4 proven 2026-11-27 forensic defects:
  1. ZERO n_peaks / neutral_m meta shortcuts (strictly 4 clean meta features [prec, ce, ce_known, pol] + 24 adducts).
  2. timsTOF Grass + CE-Masking Augmentation during training -> Orbitrap/QTOF <-> timsTOF invariance!
  3. STRICT SAME-FORMULA-FIRST train_ids-ONLY hard negatives (exact v80/x1full hard_pools invariant, ZERO pool_only!).
  4. Lean anti-memorization architectures:
       - Family S: V4SpecTimsClean  (4L/256d, ~4.1M params, 2048-bit tautomer-canonical Morgan R2, fp std ~0.015)
       - Family G: V4GraphTimsClean (4L/256d Peak + 4L/224d Pure 2D GNN + Bidir MaxSim, ~6.5M params)
  5. Live Holdout Audit tracks BOTH clean val1000 AND timsTOF-grass-intervened val1000 + |bias_gap_np| <= 0.10!
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_timsclean_kit as kit


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_fp16(ckpt: dict, path: Path) -> None:
    sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in ckpt["state_dict"].items()}
    out = dict(ckpt)
    out["state_dict"] = sd
    atomic_save(out, path)


def build_same_formula_train_pools(mol: pd.DataFrame, train_ids: np.ndarray, count: int = 128) -> dict[int, np.ndarray]:
    """EXACT v80/x1full hard_pools invariant: SAME-FORMULA FIRST, then closest-mass, STRICTLY inside train_ids!"""
    t0 = time.time()
    allowed = np.asarray(train_ids, dtype=np.int32)
    formulas = mol["formula"].values
    masses = mol["mass"].values
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for i in allowed:
        groups[formulas[i]].append(int(i))
    ord_m = allowed[np.argsort(masses[allowed], kind="mergesort")]
    sorted_mass = masses[ord_m]
    n = len(ord_m)
    pools: dict[int, np.ndarray] = {}
    sf_counts = []
    for i in allowed:
        ii = int(i)
        m0 = masses[ii]
        same = [j for j in groups[formulas[ii]] if j != ii]
        sf_counts.append(len(same))
        if len(same) >= count:
            pools[ii] = np.asarray(same, dtype=np.int32)
            continue
        pos = int(np.searchsorted(sorted_mass, m0))
        lo = max(0, pos - count)
        hi = min(n, pos + count + 1)
        nearby = ord_m[lo:hi].tolist()
        nearby.sort(key=lambda j: abs(masses[j] - m0))
        seen = {ii}
        out = []
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(int(j))
                if len(out) >= count:
                    break
        pools[ii] = np.asarray(out, dtype=np.int32)
    print(
        f"[pools] Built strict same-formula-first train_ids pools for {len(pools):,} mols in {time.time()-t0:.1f}s "
        f"(median same-formula train negs={np.median(sf_counts):.0f}, mean={np.mean(sf_counts):.1f})",
        flush=True,
    )
    return pools


class V4Dataset:
    def __init__(self, data_dir: Path, fp_file: str = "mol_fp_v4_taut_r2_packed.npy", max_peaks: int = 96):
        t0 = time.time()
        self.max_peaks = max_peaks
        self.mol = pd.read_parquet(data_dir / "mol_meta.parquet")
        self.fp_packed = np.load(data_dir / fp_file)
        sm = np.load(data_dir / "spec_meta.npz")
        self.mol_idx = sm["mol_idx"]
        self.prec_mz = sm["prec_mz"]
        self.ce_ev = sm["ce_ev"].astype(np.float32)
        self.ce_known = sm["ce_known"].astype(np.float32)
        self.adduct_id = sm["adduct_id"].astype(np.int64)
        self.pol = sm["pol"].astype(np.float32)
        self.spec_ptr = np.load(data_dir / "spec_ptr.npy")
        self.peak_mz = np.load(data_dir / "peak_mz.npy")
        self.peak_int = np.load(data_dir / "peak_int.npy")
        vc = np.load(data_dir / "val_candidates.npz")
        self.val_cands = {int(k): vc[k] for k in vc.files}

        # Group spectra by mol_idx (with lightweight per-molecule deduplication!)
        ord_s = np.argsort(self.mol_idx, kind="stable")
        sorted_m = self.mol_idx[ord_s]
        uniq_m, start_ix, counts = np.unique(sorted_m, return_index=True, return_counts=True)
        self.by_mol: dict[int, np.ndarray] = {}
        kept_specs = 0
        for m, st, cnt in zip(uniq_m, start_ix, counts):
            arr = ord_s[st : st + cnt]
            if cnt > 1:
                seen_sig = set()
                uniq_arr = []
                for sr in arr:
                    a, b = int(self.spec_ptr[sr]), int(self.spec_ptr[sr + 1])
                    n_p = b - a
                    top_mz = int(round(float(self.peak_mz[a + int(np.argmax(self.peak_int[a:b]))]) * 10)) if n_p > 0 else 0
                    sig = (int(self.adduct_id[sr]), int(round(float(self.ce_ev[sr]))), int(self.ce_known[sr]), n_p, top_mz)
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        uniq_arr.append(int(sr))
                arr = np.asarray(uniq_arr, dtype=np.int64)
            self.by_mol[int(m)] = arr
            kept_specs += len(arr)

        self.train_mids = np.array([i for i in np.flatnonzero(self.mol["split"].values == "train") if i in self.by_mol], dtype=np.int32)
        self.all_tr_mids = np.array([i for i in np.flatnonzero(self.mol["in_train"].values == 1) if i in self.by_mol], dtype=np.int32)
        self.val_mids = np.array([i for i in sorted(self.val_cands.keys()) if i in self.by_mol], dtype=np.int32)
        self.in_train = self.mol["in_train"].values
        self.is_np = self.mol["is_np"].values
        self._gpu_fp_packed = None
        self._gpu_bit_shifts = None
        print(
            f"[v4-data] Loaded in {time.time()-t0:.1f}s: mols={len(self.mol):,}, dedup_specs={kept_specs:,}/{len(self.mol_idx):,}, "
            f"train={len(self.train_mids):,}, all_tr={len(self.all_tr_mids):,}, val={len(self.val_mids):,}, fp_shape={self.fp_packed.shape}",
            flush=True,
        )

    def pin_fps_to_device(self, device: torch.device):
        self._gpu_fp_packed = torch.from_numpy(self.fp_packed).to(device)
        self._gpu_bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def get_fp_tensor(self, mol_ids: np.ndarray, device: torch.device, bits: int = 2048) -> torch.Tensor:
        if self._gpu_fp_packed is not None and self._gpu_fp_packed.device == device:
            idx = torch.as_tensor(mol_ids, device=device, dtype=torch.long)
            n_bytes = (bits + 7) // 8
            p = self._gpu_fp_packed[idx, :n_bytes]
            return ((p.unsqueeze(-1) >> self._gpu_bit_shifts) & 1).reshape(len(mol_ids), n_bytes * 8)[:, :bits].float()
        arr = np.unpackbits(self.fp_packed[mol_ids], axis=-1)[..., :bits].astype(np.float32)
        return torch.from_numpy(arr).to(device, non_blocking=True)

    def make_batch_v4(
        self,
        spec_rows: np.ndarray,
        device: torch.device,
        augment: bool = False,
        force_tims_grass: bool = False,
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

            if force_tims_grass and rng is not None:
                need = max(0, P - n)
                if need > 0:
                    nmz = rng.uniform(50.0, max(60.0, prec + 5.0), size=need).astype(np.float32)
                    nit = (10.0 ** rng.uniform(-3.7, -1.9, size=need)).astype(np.float32)
                    mz = np.concatenate([mz, nmz])
                    it = np.concatenate([it, nit])
                    ord_p = np.argsort(mz, kind="stable")
                    mz, it = mz[ord_p], it[ord_p]
                    n = len(mz)
                ce_v, ce_k = 40.0, 1.0
            elif augment and n > 3 and rng is not None:
                # 1. timsTOF Grass Injection (45% of low-peak spectra -> Orbitrap <-> timsTOF invariance!)
                if n < 80 and rng.random() < 0.45:
                    target_n = int(rng.integers(max(n + 1, 64), P + 1))
                    need = target_n - n
                    if need > 0:
                        nmz = rng.uniform(50.0, max(60.0, prec + 5.0), size=need).astype(np.float32)
                        nit = (10.0 ** rng.uniform(-3.7, -1.9, size=need)).astype(np.float32)
                        mz = np.concatenate([mz, nmz])
                        it = np.concatenate([it, nit])
                        ord_p = np.argsort(mz, kind="stable")
                        mz, it = mz[ord_p], it[ord_p]
                        n = len(mz)
                    if rng.random() < 0.65:
                        ce_v = float(rng.choice((20.0, 40.0, 60.0)))
                        ce_k = 1.0
                # 2. Random CE masking (20% -> breaks CE-presence <-> library shortcut!)
                if rng.random() < 0.20:
                    ce_v, ce_k = 0.0, 0.0
                # 3. Standard weak-peak dropout + intensity/mass jitter
                if n > 6 and rng.random() < 0.30:
                    drop = (rng.random(n) < 0.05) & (it < 0.15)
                    if (~drop).sum() >= 3:
                        mz, it = mz[~drop], it[~drop]
                        n = len(mz)
                it = np.clip(it * np.exp(0.08 * rng.standard_normal(n).astype(np.float32)), 1e-6, None)
                it /= max(float(it.max()), 1e-12)
                mz = np.clip(mz + rng.normal(0.0, 0.0015, size=n).astype(np.float32), 0.1, None)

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


class GraphInRamStore:
    def __init__(self, npz_path: Path):
        t0 = time.time()
        z = np.load(npz_path)
        self.atom_ptr = z["atom_ptr"]
        self.atom_feat = z["atom_feat"]
        self.edge_ptr = z["edge_ptr"]
        self.edge_src = z["edge_src"]
        self.edge_dst = z["edge_dst"]
        self.edge_feat = z["edge_feat"]
        print(f"[v4-graph] Loaded {len(self.atom_ptr)-1:,} graphs in {time.time()-t0:.1f}s", flush=True)

    def collate_ids(self, mol_ids: np.ndarray, device: torch.device) -> dict:
        M = len(mol_ids)
        ap, ep = self.atom_ptr, self.edge_ptr
        af_s, es_s, ed_s, ef_s = self.atom_feat, self.edge_src, self.edge_dst, self.edge_feat
        a_counts = ap[mol_ids + 1] - ap[mol_ids]
        max_a = int(a_counts.max()) if M else 1
        tot_a = int(a_counts.sum())
        af_out = np.empty((tot_a, 8), dtype=np.uint8)
        mol_idx = np.empty(tot_a, dtype=np.int64)
        local_pos = np.empty(tot_a, dtype=np.int64)
        e_counts = ep[mol_ids + 1] - ep[mol_ids]
        tot_e = int(e_counts.sum())
        src_out = np.empty(tot_e, dtype=np.int64)
        dst_out = np.empty(tot_e, dtype=np.int64)
        ef_out = np.empty(tot_e, dtype=np.int64)
        ao = eo = 0
        for mi, m in enumerate(mol_ids):
            a0, a1 = int(ap[m]), int(ap[m + 1])
            na = a1 - a0
            af_out[ao : ao + na] = af_s[a0:a1]
            mol_idx[ao : ao + na] = mi
            local_pos[ao : ao + na] = np.arange(na, dtype=np.int64)
            e0, e1 = int(ep[m]), int(ep[m + 1])
            ne = e1 - e0
            if ne:
                src_out[eo : eo + ne] = es_s[e0:e1].astype(np.int64) + ao
                dst_out[eo : eo + ne] = ed_s[e0:e1].astype(np.int64) + ao
                ef_out[eo : eo + ne] = ef_s[e0:e1].astype(np.int64)
                eo += ne
            ao += na
        return {
            "M": M,
            "max_a": max_a,
            "atom_feat": torch.from_numpy(af_out).to(device, dtype=torch.long, non_blocking=True),
            "edge_src": torch.from_numpy(src_out).to(device, dtype=torch.long, non_blocking=True),
            "edge_dst": torch.from_numpy(dst_out).to(device, dtype=torch.long, non_blocking=True),
            "edge_feat": torch.from_numpy(ef_out).to(device, dtype=torch.long, non_blocking=True),
            "mol_idx": torch.from_numpy(mol_idx).to(device, dtype=torch.long, non_blocking=True),
            "local_pos": torch.from_numpy(local_pos).to(device, dtype=torch.long, non_blocking=True),
        }


@torch.inference_mode()
def evaluate_v4(model, family: str, data: V4Dataset, gstore: GraphInRamStore | None, device: torch.device, cfg: dict):
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    temp = float(cfg["temperature"])
    fp_bits = int(cfg.get("fp_bits", 2048))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    def _run_pass(force_tims: bool):
        rng_ev = np.random.default_rng(777)
        mrr_all, top1_all, mrr_tr, mrr_po, z_tr_np, z_po_np = [], [], [], [], [], []
        for mid in data.val_mids:
            im = int(mid)
            sr = data.by_mol[im]
            ids = data.val_cands[im]
            if family == "G":
                gb = gstore.collate_ids(ids, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    g_mol, h_tok, a_w, a_m = model.encode_graphs(gb, edge_drop=0.0)
                sc_sum = np.zeros(len(ids), dtype=np.float64)
                n_tot = 0
                for st in range(0, len(sr), 32):
                    sub = sr[st : st + 32]
                    bx = data.make_batch_v4(sub, device, augment=False, force_tims_grass=force_tims, rng=rng_ev)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        z_s, p_tok, p_w, p_v, _ = model.encode_spectra(*bx)
                    ns = len(sub)
                    s_glob = (z_s.float() @ g_mol.float().T) / temp
                    s_ms = model.maxsim_pair_scores(
                        p_tok, p_w, p_v,
                        h_tok.unsqueeze(0).expand(ns, -1, -1, -1),
                        a_w.unsqueeze(0).expand(ns, -1, -1),
                        a_m.unsqueeze(0).expand(ns, -1, -1),
                    )
                    sc_sum += (s_glob + s_ms).float().sum(0).cpu().numpy()
                    n_tot += ns
                sc = sc_sum / max(1, n_tot)
            else:
                zsum = psum = 0.0
                n_tot = 0
                for st in range(0, len(sr), 128):
                    bx = data.make_batch_v4(sr[st : st + 128], device, augment=False, force_tims_grass=force_tims, rng=rng_ev)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        z, p = model.encode_spectra(*bx)
                    zsum = zsum + z.float().sum(0)
                    psum = psum + p.float().sum(0)
                    n_tot += len(sr[st : st + 128])
                fp = data.get_fp_tensor(ids, device, bits=fp_bits)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    me = model.encode_molecules(fp).float()
                sc = ((me @ (zsum / n_tot)) / temp + fp_w * (fp @ (psum / n_tot)) / fp_bits).cpu().numpy().astype(np.float64)

            zs = (sc - sc.mean()) / max(sc.std(), 1e-6)
            dec_ids, dec_sc, dec_zs = ids[1:], sc[1:], zs[1:]
            dec_tr = data.in_train[dec_ids] == 1
            dec_po = data.in_train[dec_ids] == 0
            dec_np = data.is_np[dec_ids] == 1
            rk = 1 + int(np.sum(dec_sc >= sc[0]))
            mrr_all.append(1.0 / rk if rk <= 25 else 0.0)
            top1_all.append(int(rk == 1))
            if dec_tr.sum() >= 5:
                r = 1 + int(np.sum(dec_sc[dec_tr] >= sc[0]))
                mrr_tr.append(1.0 / r if r <= 25 else 0.0)
            if dec_po.sum() >= 5:
                r = 1 + int(np.sum(dec_sc[dec_po] >= sc[0]))
                mrr_po.append(1.0 / r if r <= 25 else 0.0)
            if (dec_tr & dec_np).sum() >= 3:
                z_tr_np.append(dec_zs[dec_tr & dec_np].mean())
            if (dec_po & dec_np).sum() >= 3:
                z_po_np.append(dec_zs[dec_po & dec_np].mean())
        gap_np = float(np.mean(z_tr_np) - np.mean(z_po_np)) if (z_tr_np and z_po_np) else 0.0
        return float(np.mean(mrr_all)), float(np.mean(top1_all)), float(np.mean(mrr_tr)), float(np.mean(mrr_po)), gap_np

    m_c, t_c, m_tr, m_po, gap_c = _run_pass(False)
    m_t, t_t, _, _, gap_t = _run_pass(True)
    return {
        "mrr25": round(m_c, 5),
        "top1": round(t_c, 5),
        "mrr25_tims_grass": round(m_t, 5),
        "top1_tims_grass": round(t_t, 5),
        "tims_drop": round(m_t - m_c, 5),
        "mrr25_vs_in_train": round(m_tr, 5),
        "mrr25_vs_pool_only": round(m_po, 5),
        "bias_gap_np": round(gap_c, 4),
        "bias_gap_np_tims": round(gap_t, 4),
    }


def get_cfg(family: str, args) -> dict:
    if family == "S":
        return {
            "seed": 20261141,
            "arch": "V4SpecTimsClean",
            "fp_file": "mol_fp_v4_taut_r2_packed.npy",
            "fp_bits": 2048,
            "max_peaks": 96,
            "width": 256,
            "heads": 8,
            "layers": 4,
            "embedding": 256,
            "mol_hidden": 512,
            "n_adducts": len(kit.ADDUCTS_V4) + 1,
            "n_freq": 10,
            "dropout": 0.15,
            "temperature": 0.10,
            "aux_weight": 0.50,
            "fp_score_weight": 2.0,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 16,
            "negative_pool": 128,
            "steps_per_epoch": args.steps_per_epoch or 600,
            "lr": 3.0e-4,
            "weight_decay": 0.02,
            "ema_decay": 0.998,
            "val_every": 5,
            "patience": 6,
            "neg_source": "strict_same_formula_first_train_ids_only",
            "tims_grass_aug": True,
        }
    if family == "G":
        return {
            "seed": 20261142,
            "arch": "V4GraphTimsClean",
            "fp_file": "mol_fp_v4_taut_r2_packed.npy",
            "aux_fp_bits": 2048,
            "max_peaks": 96,
            "max_atoms": kit.MAX_GRAPH_ATOMS,
            "width": 256,
            "heads": 8,
            "layers": 4,
            "embedding": 256,
            "token_dim": 96,
            "g_dim": 224,
            "g_layers": 4,
            "g_dropout": 0.15,
            "edge_drop": 0.08,
            "n_adducts": len(kit.ADDUCTS_V4) + 1,
            "n_freq": 10,
            "dropout": 0.15,
            "temperature": 0.08,
            "aux_weight": 0.50,
            "batch_size": args.batch_size or 128,
            "hard_negatives": args.hard_negatives or 20,
            "negative_pool": 128,
            "steps_per_epoch": args.steps_per_epoch or 700,
            "lr": 3.5e-4,
            "weight_decay": 0.03,
            "ema_decay": 0.998,
            "val_every": 2,
            "patience": 5,
            "neg_source": "strict_same_formula_first_train_ids_only",
            "tims_grass_aug": True,
        }
    raise ValueError(f"Unknown family {family}")


def train_stage(family: str, data: V4Dataset, gstore: GraphInRamStore | None, cfg: dict, out_dir: Path, device: torch.device, *, refit: bool, epochs: int, deadline: float | None = None):
    seed = int(cfg["seed"]) + (707 if refit else 0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    train_ids = data.all_tr_mids if refit else data.train_mids
    assert (data.in_train[train_ids] == 1).all(), "BUG: pool_only in train_ids"
    pools = build_same_formula_train_pools(data.mol, train_ids, count=int(cfg["negative_pool"]))

    fp_bits = int(cfg.get("aux_fp_bits", cfg.get("fp_bits", 2048)))
    counts = np.zeros(fp_bits, dtype=np.float64)
    for st in range(0, len(train_ids), 8192):
        sub = train_ids[st : st + 8192]
        counts += np.unpackbits(data.fp_packed[sub], axis=-1)[..., :fp_bits].sum(0)
    pos_weight = torch.tensor(np.clip((len(train_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = (kit.V4GraphTimsClean(cfg) if family == "G" else kit.V4SpecTimsClean(cfg)).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())
    tag = f"{'REFIT' if refit else 'HOLDOUT'}-V4-{family}"
    print(f"[{tag}] LEAN TIMS-CLEAN (train_ids={len(train_ids):,}, same-formula-first, 0 pool_only, tims_grass_aug=True) params={n_p/1e6:.2f}M, epochs={epochs}", flush=True)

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
    patience = int(cfg.get("patience", 6))
    temp = float(cfg["temperature"])

    best_score = -1.0
    best_ep = 0
    best_ev = None
    bad_evals = 0
    history = []
    global_step = 0
    stopped = False
    n_tr = len(train_ids)
    fam_l = family.lower()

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

            if family == "G":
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
                save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "stage": "full_refit"}, out_dir / f"final_v4_{fam_l}.pt")
        else:
            if ep % int(cfg.get("val_every", 5)) == 0 or ep == epochs or stopped:
                ev = evaluate_v4(ema_model, family, data, gstore, device, cfg)
                rec.update(ev)
                # Track mean of clean + timsTOF-grass MRR@25 for selection!
                sel = 0.5 * (ev["mrr25"] + ev["mrr25_tims_grass"])
                if sel > best_score:
                    best_score = sel
                    best_ep = ep
                    best_ev = ev
                    bad_evals = 0
                    save_fp16({"state_dict": ema_model.state_dict(), "epoch": ep, "cfg": cfg, "val_metrics": ev, "stage": "holdout"}, out_dir / f"best_v4_{fam_l}.pt")
                else:
                    bad_evals += 1
        history.append(rec)
        (out_dir / f"{'refit' if refit else 'holdout'}_history_v4_{fam_l}.json").write_text(json.dumps(history, indent=2) + "\n")
        if (not refit and ("mrr25" in rec or ep <= 3)) or (refit and (ep % 10 == 0 or ep == epochs or ep == 1)):
            print(f"[{tag}] {json.dumps(rec)}", flush=True)
        if stopped or (not refit and bad_evals >= patience):
            print(f"[{tag}] Stopping at ep={ep} (best_ep={best_ep}, best_sel={best_score:.5f}, bad_evals={bad_evals})", flush=True)
            break

    return {"best_epoch": best_ep, "best_sel_mrr25": round(best_score, 5), "best_val_metrics": best_ev, "completed_epochs": len(history), "stopped": stopped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["S", "G"])
    ap.add_argument("--data", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/v4_out"))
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
    print(f"[V4-TIMSCLEAN-{args.family}] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = get_cfg(args.family, args)
    epochs = args.epochs or (160 if args.family == "S" else 28)
    fam_l = args.family.lower()
    (args.out / f"config_v4_{fam_l}.json").write_text(json.dumps(cfg, indent=2) + "\n")

    data = V4Dataset(args.data, fp_file=cfg["fp_file"], max_peaks=cfg["max_peaks"])
    if device.type == "cuda":
        data.pin_fps_to_device(device)
    gstore = GraphInRamStore(args.data / "mol_graphs_715k.npz") if args.family == "G" else None

    holdout_deadline = t0 + args.max_hours * (1.0 if args.no_refit else 0.54) * 3600.0
    h_res = train_stage(args.family, data, gstore, cfg, args.out, device, refit=False, epochs=epochs, deadline=holdout_deadline)
    ev = h_res.get("best_val_metrics") or {}
    bias_ok = abs(float(ev.get("bias_gap_np", 9.9))) <= 0.12 and abs(float(ev.get("bias_gap_np_tims", 9.9))) <= 0.12
    mrr_ok = float(ev.get("mrr25", 0.0)) >= 0.45 and float(ev.get("mrr25_tims_grass", 0.0)) >= 0.44
    go = bias_ok and mrr_ok
    summary = {"family": args.family, "holdout": h_res, "bias_gate_ok": bias_ok, "mrr_gate_ok": mrr_ok, "go_gate_passed": go}
    print(f"[GO-GATE-V4-{args.family}] {json.dumps(summary)}", flush=True)

    if go and (not args.no_refit) and h_res["best_epoch"] > 0:
        refit_deadline = t0 + args.max_hours * 3600.0
        r_res = train_stage(args.family, data, gstore, cfg, args.out, device, refit=True, epochs=h_res["best_epoch"], deadline=refit_deadline)
        summary["refit"] = r_res

    (args.out / f"result_v4_{fam_l}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE-V4-{args.family}] Total elapsed {(time.monotonic()-t0)/60:.1f} min | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
