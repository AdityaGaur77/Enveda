#!/usr/bin/env python3
"""Build `cv_v7g_top25_cache.npz` for Stage-1 zero-leakage TimNP-CV-500 evaluation of
V7 CrossPhys, V9 FwdFrag, V10 FwdFrag, and V11 IsomerCross using the CV `V7-G_XINST` checkpoint.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v4_timsclean as v4t
import train_v7_g_xinst as v7t
import v7_xinst_kit as kit7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Preprocessed scorer_v2_next_data directory")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to CV V7-G_XINST checkpoint (v7_g_xinst_best/final_model.pt)")
    ap.add_argument("--out", type=Path, default=Path("./cv_v7g_top25_cache.npz"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    data = v7t.V7XInstDataset(args.data, fp_file="mol_fp_v4_taut_r2_packed.npy", max_peaks=96)
    val_mids = data.timnp_val_mids.astype(np.int64)
    val_is_enp = data.timnp_is_enp.astype(bool)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = kit7.V7GraphXInst(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    gstore = v4t.GraphInRamStore(args.data / "mol_graphs_715k.npz")
    temp = float(ck["cfg"]["temperature"])
    print(f"[cache] Loaded CV V7-G_XINST ep={ck.get('epoch')} on {device}; scoring {len(val_mids)} TimNP-CV-500 mols...", flush=True)

    top25_cids_arr = np.zeros((len(val_mids), 25), dtype=np.int64)
    top25_v7_arr = np.zeros((len(val_mids), 25), dtype=np.float32)
    ranks_v7 = np.zeros(len(val_mids), dtype=np.int32)
    q_weights_list = []

    with torch.inference_mode():
        for idx_m, mid in enumerate(val_mids):
            im = int(mid)
            sr = data.by_mol_tims[im]
            ids = data.timnp_val_cands[im]
            gb = gstore.collate_ids(ids, device)
            g_mol, h_tok, a_w, a_m = model.encode_graphs(gb, edge_drop=0.0)
            sc_list, q_list = [], []
            for st in range(0, len(sr), 32):
                sub = sr[st : st + 32]
                bx = data.make_batch_phys(sub, device, augment=False, rng=None)
                z_s, p_tok, p_w, p_v, _, _, q_s = model.encode_spectra_with_quality(*bx)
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
            sc_mat = np.concatenate(sc_list, axis=0)
            q_vec = np.concatenate(q_list, axis=0)
            q_shift = q_vec - q_vec.max()
            w_attn = np.exp(q_shift)
            w_attn = w_attn / max(float(w_attn.sum()), 1e-12)
            sc_attn = (w_attn[:, None] * sc_mat).sum(0)
            order = np.argsort(-sc_attn)
            rk = 1 + int(np.sum(sc_attn[1:] >= sc_attn[0]))
            ranks_v7[idx_m] = rk
            top25_cids_arr[idx_m] = ids[order[:25]]
            top25_v7_arr[idx_m] = sc_attn[order[:25]]
            q_weights_list.append(w_attn.astype(np.float32))
            if (idx_m + 1) % 100 == 0 or (idx_m + 1) == len(val_mids):
                print(f"  scored {idx_m+1}/{len(val_mids)} ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(
        args.out,
        val_mids=val_mids,
        val_is_enp=val_is_enp,
        top25_cids=top25_cids_arr,
        top25_v7_scores=top25_v7_arr,
        ranks_v7=ranks_v7,
        q_weights=np.array(q_weights_list, dtype=object),
    )
    mrr = float(np.mean(np.where(ranks_v7 <= 25, 1.0 / ranks_v7, 0.0)))
    print(f"[cache] Saved {args.out} in {time.time()-t0:.1f}s | CV V7-G_XINST MRR@25={mrr:.5f}, Top-1={(ranks_v7==1).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
