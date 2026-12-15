#!/usr/bin/env python3
"""Prepare compact in-RAM training & leak-free validation dataset for Scorer-V2-Next on local CPU (ZERO GPU).

Outputs to --out (total ~850 MB):
  - mol_meta.parquet      (mass-sorted union of 710k pool_meta + all train.parquet unique ik14s)
  - mol_fp_packed.npy     ([N_mol, 533] uint8 = Morgan R2 2048 + Morgan R3 2048 + MACCS 167)
  - spec_meta.npz         (mol_idx, prec_mz, neutral_m, ce_ev, ce_known, adduct_id, pol, is_np_lib, adduct_orig_v1_id)
  - spec_ptr.npy          ([N_spec+1] int64 CSR offsets)
  - peak_mz.npy           ([total_peaks] float32, capped to top-96 by intensity, sorted by mz)
  - peak_int.npy          ([total_peaks] float16, normalized to base peak=1)
  - val_candidates.npz    (for 1,000 strictly Murcko-scaffold-held-out NP mols ALSO in v80 validation split:
                           true mol_idx + up to 255 real ±10 ppm / same-formula pool_meta decoys)
  - prep_meta.json        (summary statistics)
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer_v2_kit as kit

RDLogger.DisableLog("rdApp.*")

NP_LIBS = {"riken", "gnps", "massbank", "mona", "msdial", "enveda-np-examples", "masaryk", "spectraverse"}
V1_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-"]
V1_ADD_MAP = {a: i + 1 for i, a in enumerate(V1_ADDUCTS)}

_R2 = None
_R3 = None


def _init_mol_worker():
    global _R2, _R3
    RDLogger.DisableLog("rdApp.*")
    _R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=kit.FP_BITS_R2)
    _R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=kit.FP_BITS_R3)


def _featurize_mol_chunk(rows):
    """rows: list of (smiles, need_scaffold: bool) -> (packed_fps [n,533], masses [n], formulas [n], scaffolds [n], valid [n])."""
    n = len(rows)
    fps = np.zeros((n, kit.FP_PACKED_BYTES), dtype=np.uint8)
    masses = np.zeros(n, dtype=np.float64)
    formulas = [""] * n
    scaffolds = [""] * n
    valid = np.zeros(n, dtype=np.uint8)
    for i, (smi, need_scaf) in enumerate(rows):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        fp_r2 = _R2.GetFingerprintAsNumPy(m)
        fp_r3 = _R3.GetFingerprintAsNumPy(m)
        fp_maccs = np.zeros(kit.FP_BITS_MACCS, dtype=np.uint8)
        on = list(MACCSkeys.GenMACCSKeys(m).GetOnBits())
        if on:
            fp_maccs[on] = 1
        fps[i] = np.packbits(np.concatenate([fp_r2, fp_r3, fp_maccs]))
        masses[i] = rdMolDescriptors.CalcExactMolWt(m)
        formulas[i] = rdMolDescriptors.CalcMolFormula(m)
        if need_scaf:
            try:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                scaffolds[i] = sc if sc else f"NOSCAF_{formulas[i]}"
            except Exception:
                scaffolds[i] = f"ERR_{i}"
        valid[i] = 1
    return fps, masses, formulas, scaffolds, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("../Enveda_CASMI_storage/datasets/competition/train.parquet"))
    ap.add_argument(
        "--pool",
        type=Path,
        default=Path(
            "../Enveda_CASMI_storage/datasets/v42/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9/casmi26-v2-pool/pool_meta.parquet"
        ),
    )
    ap.add_argument(
        "--v80-manifest",
        type=Path,
        default=Path("../Enveda_CASMI_storage/models/public_scorers/v80/kit_staged/spectrum_split_manifest.parquet"),
    )
    ap.add_argument("--out", type=Path, default=Path("../Enveda_CASMI_storage/datasets/scorer_v2_next_data"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--val-mols", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[prep] Starting on {args.workers} CPU workers -> {args.out}", flush=True)

    # 1. Build unified molecule table (710k pool_meta + any extra train.parquet unique ik14s)
    pool = pd.read_parquet(args.pool, columns=["key", "smiles", "src"])
    pool = pool.drop_duplicates("key").rename(columns={"key": "ik14"})
    pool["in_pool"] = 1

    tr_keys = pd.read_parquet(args.train, columns=["inchikey14", "normalized_smiles", "ingest_lib"])
    tr_np_keys = set(tr_keys.loc[tr_keys["ingest_lib"].isin(NP_LIBS), "inchikey14"].unique())
    tr_e180ex_keys = set(tr_keys.loc[tr_keys["ingest_lib"] == "enveda-np-examples", "inchikey14"].unique())
    tr_uniq = tr_keys.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].rename(
        columns={"inchikey14": "ik14", "normalized_smiles": "smiles"}
    )
    train_key_set = set(tr_uniq["ik14"])
    del tr_keys
    gc.collect()

    pool_key_set = set(pool["ik14"])
    extra_tr = tr_uniq[~tr_uniq["ik14"].isin(pool_key_set)].copy()
    extra_tr["src"] = 1
    extra_tr["in_pool"] = 0
    mols = pd.concat([pool[["ik14", "smiles", "src", "in_pool"]], extra_tr[["ik14", "smiles", "src", "in_pool"]]], ignore_index=True)
    mols["in_train"] = mols["ik14"].isin(train_key_set).astype(np.uint8)
    mols["is_np"] = ((mols["src"] >= 2) | mols["ik14"].isin(tr_np_keys)).astype(np.uint8)
    print(
        f"[prep] Unified molecules: {len(mols):,} (pool={len(pool):,}, extra_train={len(extra_tr):,}, "
        f"in_train={int(mols['in_train'].sum()):,}, train_NP={int(((mols['in_train']==1)&(mols['is_np']==1)).sum()):,})",
        flush=True,
    )

    # 2. Compute packed 4263-bit Multi-FP + exact mass + formula + Murcko scaffold (for train molecules)
    t1 = time.time()
    work_items = list(zip(mols["smiles"].tolist(), (mols["in_train"] == 1).tolist()))
    chunk_sz = 6000
    chunks = [work_items[i : i + chunk_sz] for i in range(0, len(work_items), chunk_sz)]
    fps_l, mass_l, form_l, scaf_l, val_l = [], [], [], [], []
    with mp.Pool(args.workers, initializer=_init_mol_worker) as P:
        for done, (fp_c, m_c, f_c, s_c, v_c) in enumerate(P.imap(_featurize_mol_chunk, chunks, chunksize=1), 1):
            fps_l.append(fp_c)
            mass_l.append(m_c)
            form_l.extend(f_c)
            scaf_l.extend(s_c)
            val_l.append(v_c)
            if done % 20 == 0 or done == len(chunks):
                print(f"  mol featurization {done}/{len(chunks)} ({time.time()-t1:.0f}s)", flush=True)

    fps = np.vstack(fps_l)
    masses = np.concatenate(mass_l)
    valid = np.concatenate(val_l)
    mols["mass"] = masses
    mols["formula"] = form_l
    mols["scaffold"] = scaf_l
    mols["valid"] = valid
    keep_mask = valid == 1
    mols = mols.loc[keep_mask].reset_index(drop=True)
    fps = fps[keep_mask]

    # Sort molecules by exact mass so ±15 ppm hard-negative lookup is O(log N) searchsorted!
    order = np.argsort(mols["mass"].values, kind="mergesort")
    mols = mols.iloc[order].reset_index(drop=True)
    fps = np.ascontiguousarray(fps[order])
    del fps_l, mass_l, val_l, form_l, scaf_l
    gc.collect()
    print(f"[prep] Featurized & mass-sorted {len(mols):,} valid molecules in {time.time()-t1:.1f}s (fps={fps.nbytes/1e6:.1f} MB)", flush=True)

    # 3. Build strict Murcko-scaffold-held-out NP validation split aligned with v80's validation keys
    v80_man = pd.read_parquet(args.v80_manifest, columns=["key", "split"])
    v80_val_keys = set(v80_man.loc[v80_man["split"] == "validation", "key"].unique())
    del v80_man

    # Candidate val scaffolds: scaffolds that appear ONLY in v80 validation (or select NP mols in v80_val and quarantine their entire scaffold from train!)
    tr_df = mols[mols["in_train"] == 1]
    np_v80_val = tr_df[(tr_df["is_np"] == 1) & (tr_df["ik14"].isin(v80_val_keys)) & (~tr_df["ik14"].isin(tr_e180ex_keys))]
    # Prefer scaffolds with small-to-medium size (1..8 mols) so quarantining entire scaffold doesn't drop huge training families
    scaf_counts = tr_df["scaffold"].value_counts()
    elig = np_v80_val[np_v80_val["scaffold"].map(scaf_counts) <= 8].copy()
    rng = np.random.default_rng(20261125)
    elig_scafs = elig["scaffold"].unique()
    rng.shuffle(elig_scafs)
    val_mids = []
    quarantined_scafs = set()
    for sc in elig_scafs:
        sub_ids = elig.index[elig["scaffold"] == sc].tolist()
        quarantined_scafs.add(sc)
        val_mids.extend(sub_ids)
        if len(val_mids) >= args.val_mols:
            break
    val_mids = sorted(val_mids[: args.val_mols])
    val_mid_set = set(val_mids)

    # Split labels: 'val' (1000 unseen-scaffold v80-val NPs), 'quarantine' (other train mols sharing a val scaffold), 'train' (all other train mols), 'pool_only'
    splits = np.full(len(mols), "pool_only", dtype=object)
    for idx in tr_df.index:
        if idx in val_mid_set:
            splits[idx] = "val"
        elif mols.at[idx, "scaffold"] in quarantined_scafs:
            splits[idx] = "quarantine"
        else:
            splits[idx] = "train"
    mols["split"] = splits
    n_tr = int((mols["split"] == "train").sum())
    n_va = int((mols["split"] == "val").sum())
    n_qu = int((mols["split"] == "quarantine").sum())
    assert not (set(mols.loc[mols["split"] == "train", "scaffold"]) & set(mols.loc[mols["split"] == "val", "scaffold"]))
    print(f"[prep] Strict Murcko scaffold split: train={n_tr:,}, val={n_va:,} (all in v80 val & is_np=1), quarantined_same_scaf={n_qu:,}", flush=True)

    # 4. Build realistic exact-mass ±10 ppm + same-formula validation candidate pools from ALL 710k pool_meta!
    mass_arr = mols["mass"].values
    form_arr = mols["formula"].values
    in_pool_arr = mols["in_pool"].values
    form_to_pool = {}
    for idx in np.flatnonzero(in_pool_arr == 1):
        form_to_pool.setdefault(form_arr[idx], []).append(int(idx))

    val_cands = {}
    same_form_counts = []
    for mid in val_mids:
        m0 = mass_arr[mid]
        f0 = form_arr[mid]
        same = [j for j in form_to_pool.get(f0, []) if j != mid]
        # Exact ±10 ppm mass window in full 710k pool
        lo = int(np.searchsorted(mass_arr, m0 * (1.0 - 10e-6), "left"))
        hi = int(np.searchsorted(mass_arr, m0 * (1.0 + 10e-6), "right"))
        win = [int(j) for j in range(lo, hi) if j != mid and in_pool_arr[j] == 1]
        # If fewer than 255 in ±10 ppm, pad with closest mass pool neighbors
        if len(set(same) | set(win)) < 255:
            lo2 = max(0, mid - 260)
            hi2 = min(len(mass_arr), mid + 261)
            extra = [int(j) for j in range(lo2, hi2) if j != mid and in_pool_arr[j] == 1]
            extra.sort(key=lambda j: abs(mass_arr[j] - m0))
        else:
            extra = []
        seen = {int(mid)}
        out = [int(mid)]
        # Prioritize same-formula first (hardest competition decoys!), then ±10 ppm, then nearest mass
        rng.shuffle(same)
        for j in same + win + extra:
            if j not in seen:
                seen.add(j)
                out.append(j)
                if len(out) >= 256:
                    break
        same_form_counts.append(min(len(same), 255))
        val_cands[str(mid)] = np.asarray(out, dtype=np.int32)
    print(f"[prep] Val candidate pools built (median same-formula pool decoys={np.median(same_form_counts):.0f}, mean={np.mean(same_form_counts):.1f})", flush=True)

    # 5. Stream train.parquet row-group by row-group -> compact CSR arrays
    t2 = time.time()
    ik_to_mid = dict(zip(mols["ik14"].tolist(), range(len(mols))))
    pf = pq.ParquetFile(args.train)
    cols = ["inchikey14", "ingest_lib", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]

    s_mid, s_prec, s_neut, s_ce, s_cek, s_add, s_add_v1, s_pol, s_nplib = [], [], [], [], [], [], [], [], []
    mz_chunks, it_chunks, lens = [], [], []
    max_p = args.max_peaks

    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        iks = df["inchikey14"].tolist()
        libs = df["ingest_lib"].tolist()
        modes = df["ionization_mode"].tolist()
        adds = df["adduct"].tolist()
        precs = df["precursor_mz"].values
        mzs_col = df["ms2_mzs"].tolist()
        its_col = df["ms2_normalized_intensities"].tolist()
        ces_col = df["collision_energy_ev"].tolist()

        rg_mz, rg_it = [], []
        for ik, lib, mode, add, prec, mz_a, it_a, ce_a in zip(iks, libs, modes, adds, precs, mzs_col, its_col, ces_col):
            mid = ik_to_mid.get(ik)
            if mid is None or not np.isfinite(prec) or prec <= 0:
                continue
            mz = np.asarray(mz_a, dtype=np.float32)
            it = np.asarray(it_a, dtype=np.float32)
            if len(mz) != len(it) or len(mz) < 3:
                continue
            keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
            mz, it = mz[keep], it[keep]
            if len(mz) < 3:
                continue
            if len(mz) > max_p:
                ix = np.argpartition(-it, max_p)[:max_p]
                mz, it = mz[ix], it[ix]
            ord_p = np.argsort(mz, kind="stable")
            mz, it = mz[ord_p], it[ord_p]
            it = it / max(float(it.max()), 1e-12)

            pol = kit.parse_pol(mode, add)
            neut = kit.est_neutral_mass(float(prec), add, pol)
            ce_v, ce_k = kit.parse_ce(ce_a)
            s_mid.append(mid)
            s_prec.append(float(prec))
            s_neut.append(float(neut))
            s_ce.append(float(np.clip(ce_v, 0.0, 500.0)))
            s_cek.append(int(ce_k > 0.5))
            s_add.append(kit.adduct_to_index(add))
            s_add_v1.append(V1_ADD_MAP.get(str(add), 0))
            s_pol.append(int(pol))
            s_nplib.append(1 if lib in NP_LIBS else 0)
            rg_mz.append(mz)
            rg_it.append(it.astype(np.float16))
            lens.append(len(mz))

        if rg_mz:
            mz_chunks.append(np.concatenate(rg_mz))
            it_chunks.append(np.concatenate(rg_it))
        if (rg + 1) % 5 == 0 or rg + 1 == pf.metadata.num_row_groups:
            print(f"  streamed row_group {rg+1}/{pf.metadata.num_row_groups}, kept_specs={len(s_mid):,} ({time.time()-t2:.0f}s)", flush=True)

    spec_ptr = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=spec_ptr[1:])
    peak_mz = np.concatenate(mz_chunks)
    peak_int = np.concatenate(it_chunks)

    # Save everything cleanly
    mols.drop(columns=["valid"]).to_parquet(args.out / "mol_meta.parquet", index=False)
    np.save(args.out / "mol_fp_packed.npy", fps)
    np.savez(
        args.out / "spec_meta.npz",
        mol_idx=np.asarray(s_mid, dtype=np.int32),
        prec_mz=np.asarray(s_prec, dtype=np.float32),
        neutral_m=np.asarray(s_neut, dtype=np.float32),
        ce_ev=np.asarray(s_ce, dtype=np.float16),
        ce_known=np.asarray(s_cek, dtype=np.uint8),
        adduct_id=np.asarray(s_add, dtype=np.uint8),
        adduct_v1_id=np.asarray(s_add_v1, dtype=np.uint8),
        pol=np.asarray(s_pol, dtype=np.int8),
        is_np_lib=np.asarray(s_nplib, dtype=np.uint8),
    )
    np.save(args.out / "spec_ptr.npy", spec_ptr)
    np.save(args.out / "peak_mz.npy", peak_mz)
    np.save(args.out / "peak_int.npy", peak_int)
    np.savez_compressed(args.out / "val_candidates.npz", **val_cands)

    v2_known_rate = float((np.asarray(s_add) > 0).mean())
    v1_known_rate = float((np.asarray(s_add_v1) > 0).mean())
    meta = {
        "n_molecules": int(len(mols)),
        "n_train_mols": n_tr,
        "n_val_mols": n_va,
        "n_quarantine_mols": n_qu,
        "n_spectra": int(len(s_mid)),
        "total_peaks": int(len(peak_mz)),
        "avg_peaks_per_spec": round(float(len(peak_mz) / max(1, len(s_mid))), 2),
        "adduct_known_rate_v1": round(v1_known_rate, 4),
        "adduct_known_rate_v2": round(v2_known_rate, 4),
        "median_val_same_formula_decoys": float(np.median(same_form_counts)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep] DONE in {time.time()-t0:.1f}s! {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
