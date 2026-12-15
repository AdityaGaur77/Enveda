#!/usr/bin/env python3
"""Build exact 1-to-1 `spec_is_tims.npy` + strictly Murcko-scaffold-held-out `TimNP-CV-500`
real Enveda timsTOF Natural Products benchmark (zero scaffold leakage across ALL instruments!).

Outputs:
  1. <DATA_DIR>/spec_is_tims.npy             (uint8, N_spec=2,440,569; 1=timsTOF, 0=non-timsTOF)
  2. <DATA_DIR>/spec_is_enp.npy              (uint8, N_spec=2,440,569; 1=enveda-np-examples)
  3. <DATA_DIR>/timnp_cv500_meta.npz         (timnp_val_mids, train_exclude_mask, cv_train_mask, paired_train_mids, paired_all_mids)
  4. <DATA_DIR>/val_candidates_timnp500.npz  (500 mols x 256 hard same-formula/+-10ppm candidates)
  5. <EVAL_DIR>/timnp_cv500_summary.json + timnp_cv500_fullpool10ppm.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("./scorer_v2_next_data"))
    ap.add_argument("--train", type=Path, default=Path("./train.parquet"))
    ap.add_argument("--eval-out", type=Path, default=Path("./eval_cache/timnp_cv500"))
    args = ap.parse_args()

    t0 = time.time()
    DATA_DIR = args.data
    TRAIN_PQ = args.train
    EVAL_DIR = args.eval_out
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    mols = pd.read_parquet(DATA_DIR / "mol_meta.parquet")
    sm = np.load(DATA_DIR / "spec_meta.npz")
    ref_mid = sm["mol_idx"]
    ref_prec = sm["prec_mz"]
    ik_to_mid = dict(zip(mols["ik14"].tolist(), range(len(mols))))

    # 1. Stream train.parquet with exact same filter as prep_scorer_v2_data.py -> exact 1-to-1 spec_is_tims & spec_is_enp
    pf = pq.ParquetFile(TRAIN_PQ)
    cols = ["inchikey14", "ingest_lib", "instrument_type", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    s_mid, s_prec, s_tims, s_enp = [], [], [], []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for ik, lib, inst, prec, mz_a, it_a in zip(
            df["inchikey14"].tolist(),
            df["ingest_lib"].tolist(),
            df["instrument_type"].tolist(),
            df["precursor_mz"].values,
            df["ms2_mzs"].tolist(),
            df["ms2_normalized_intensities"].tolist(),
        ):
            mid = ik_to_mid.get(ik)
            if mid is None or not np.isfinite(prec) or prec <= 0:
                continue
            mz = np.asarray(mz_a, dtype=np.float32)
            it = np.asarray(it_a, dtype=np.float32)
            if len(mz) != len(it) or len(mz) < 3:
                continue
            keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
            if int(keep.sum()) < 3:
                continue
            s_mid.append(mid)
            s_prec.append(np.float32(prec))
            s_tims.append(1 if str(inst) == "timsTOF" else 0)
            s_enp.append(1 if str(lib) == "enveda-np-examples" else 0)
        if (rg + 1) % 5 == 0 or rg + 1 == pf.metadata.num_row_groups:
            print(f"[align] rg {rg+1}/{pf.metadata.num_row_groups}, kept={len(s_mid):,} ({time.time()-t0:.1f}s)", flush=True)

    s_mid = np.asarray(s_mid, dtype=np.int32)
    s_prec = np.asarray(s_prec, dtype=np.float32)
    s_tims = np.asarray(s_tims, dtype=np.uint8)
    s_enp = np.asarray(s_enp, dtype=np.uint8)

    assert len(s_mid) == len(ref_mid), f"Row count mismatch: {len(s_mid)} vs {len(ref_mid)}"
    assert np.array_equal(s_mid, ref_mid), "mol_idx mismatch with spec_meta.npz!"
    assert np.allclose(s_prec, ref_prec, atol=1e-4, rtol=1e-5), "prec_mz mismatch with spec_meta.npz!"
    print(f"[align] 100% EXACT 1-to-1 alignment verified! N={len(s_mid):,}, timsTOF={int(s_tims.sum()):,}, enp={int(s_enp.sum()):,}")

    np.save(DATA_DIR / "spec_is_tims.npy", s_tims)
    np.save(DATA_DIR / "spec_is_enp.npy", s_enp)

    # 2. Identify molecules with timsTOF spectra, non-timsTOF spectra, and enveda-np-examples
    tims_mids = set(np.unique(s_mid[s_tims == 1]).tolist())
    nontims_mids = set(np.unique(s_mid[s_tims == 0]).tolist())
    enp_mids = set(np.unique(s_mid[s_enp == 1]).tolist())
    paired_all = tims_mids & nontims_mids

    mols["has_tims"] = mols.index.isin(tims_mids)
    mols["has_nontims"] = mols.index.isin(nontims_mids)
    mols["is_enp"] = mols.index.isin(enp_mids)

    # Count total in_train molecules per Murcko scaffold
    tr_df = mols[mols["in_train"] == 1]
    scaf_train_cnt = tr_df["scaffold"].value_counts().to_dict()

    # Eligible real timsTOF NP molecules: has_tims & is_np==1 & specific non-generic scaffold (<=200 train mols, not NOSCAF)
    elig = mols[
        mols["has_tims"]
        & (mols["is_np"] == 1)
        & (~mols["scaffold"].astype(str).str.startswith("NOSCAF"))
        & (mols["scaffold"].map(scaf_train_cnt).fillna(999999) <= 200)
    ].copy()
    print(f"[split] Eligible timsTOF NPs (non-generic scaffold <=200 train mols): {len(elig)} (enp={int(elig['is_enp'].sum())}, unique scafs={elig['scaffold'].nunique()})")

    # Build TimNP-CV-500: take ALL eligible enveda-np-examples scaffolds first (~210 mols),
    # then sample remaining enveda-180 NP scaffolds deterministically to reach exactly 500 molecules!
    rng = np.random.default_rng(20261130)
    enp_scafs = sorted(elig.loc[elig["is_enp"], "scaffold"].unique().tolist())
    other_scafs = sorted(set(elig["scaffold"].unique().tolist()) - set(enp_scafs))
    rng.shuffle(other_scafs)

    val_mids_set = set()
    val_scafs = set()
    for sc in enp_scafs:
        m_sc = elig.index[elig["scaffold"] == sc].tolist()
        val_scafs.add(sc)
        val_mids_set.update(m_sc)
    for sc in other_scafs:
        if len(val_mids_set) >= 500:
            break
        m_sc = elig.index[elig["scaffold"] == sc].tolist()
        if len(val_mids_set) + len(m_sc) <= 500:
            val_scafs.add(sc)
            val_mids_set.update(m_sc)
    for sc in other_scafs:
        if len(val_mids_set) >= 500:
            break
        if sc in val_scafs:
            continue
        m_sc = elig.index[elig["scaffold"] == sc].tolist()
        if len(m_sc) == 1:
            val_scafs.add(sc)
            val_mids_set.update(m_sc)

    timnp_val_mids = np.asarray(sorted(val_mids_set), dtype=np.int32)
    assert len(timnp_val_mids) == 500, f"Expected 500, got {len(timnp_val_mids)}"

    # Exclude EVERY molecule sharing ANY scaffold with TimNP-CV-500 OR val1000 from CV training!
    val1000_scafs = set(mols.loc[mols["split"].isin(["val", "quarantine"]), "scaffold"].unique().tolist())
    all_excl_scafs = val_scafs | val1000_scafs
    train_exclude_mask = mols["scaffold"].isin(all_excl_scafs).values | mols.index.isin(val_mids_set) | mols["split"].isin(["val", "quarantine"]).values

    # Verify ZERO scaffold overlap between CV-train and TimNP-CV-500 or val1000!
    cv_train_mask = (mols["in_train"] == 1).values & (~train_exclude_mask)
    cv_train_scafs = set(mols.loc[cv_train_mask, "scaffold"].unique().tolist())
    assert len(cv_train_scafs & val_scafs) == 0, "LEAKAGE with TimNP-CV-500 scaffolds!"
    assert len(cv_train_scafs & val1000_scafs) == 0, "LEAKAGE with val1000 scaffolds!"

    cv_train_mids_set = set(np.flatnonzero(cv_train_mask).tolist())
    paired_train_mids = np.asarray(sorted(paired_all & cv_train_mids_set), dtype=np.int32)
    paired_train_np = int(mols.loc[paired_train_mids, "is_np"].sum())

    print(f"[split] TimNP-CV-500 built: N={len(timnp_val_mids)} (enp={int(mols.loc[timnp_val_mids, 'is_enp'].sum())}, scafs={len(val_scafs)})")
    print(f"[split] CV-train molecules: {int(cv_train_mask.sum()):,} / {int((mols['in_train']==1).sum()):,} ({int(cv_train_mask.sum())/(mols['in_train']==1).sum()*100:.2f}%)")
    print(f"[split] Paired (timsTOF + non-timsTOF) molecules strictly inside CV-train: {len(paired_train_mids):,} (of which NP={paired_train_np:,})")

    np.savez_compressed(
        DATA_DIR / "timnp_cv500_meta.npz",
        timnp_val_mids=timnp_val_mids,
        train_exclude_mask=train_exclude_mask.astype(np.bool_),
        cv_train_mask=cv_train_mask.astype(np.bool_),
        paired_train_mids=paired_train_mids,
        paired_all_mids=np.asarray(sorted(paired_all), dtype=np.int32),
    )

    # 3. Build 256 hard candidates per TimNP-CV-500 molecule
    mass_arr = mols["mass"].values
    form_arr = mols["formula"].values
    in_pool_arr = mols["in_pool"].values
    form_to_pool = {}
    for idx in np.flatnonzero(in_pool_arr == 1):
        form_to_pool.setdefault(form_arr[idx], []).append(int(idx))

    val_cands = {}
    fullpool_rows = []
    same_cnts, win10_cnts = [], []
    for mid in timnp_val_mids.tolist():
        m0 = float(mass_arr[mid])
        f0 = form_arr[mid]
        same = [j for j in form_to_pool.get(f0, []) if j != mid]
        lo = int(np.searchsorted(mass_arr, m0 * (1.0 - 10e-6), "left"))
        hi = int(np.searchsorted(mass_arr, m0 * (1.0 + 10e-6), "right"))
        win = [int(j) for j in range(lo, hi) if j != mid and in_pool_arr[j] == 1]
        win10_cnts.append(len(win) + 1)

        for j in [mid] + win:
            fullpool_rows.append(
                dict(
                    mol_idx_query=mid,
                    mol_idx_cand=j,
                    is_true=(j == mid),
                    in_train=int(mols.at[j, "in_train"]),
                    is_np=int(mols.at[j, "is_np"]),
                    same_formula=(form_arr[j] == f0),
                )
            )

        if len(set(same) | set(win)) < 255:
            lo2 = max(0, mid - 260)
            hi2 = min(len(mass_arr), mid + 261)
            extra = [int(j) for j in range(lo2, hi2) if j != mid and in_pool_arr[j] == 1]
            extra.sort(key=lambda j: abs(mass_arr[j] - m0))
        else:
            extra = []
        seen = {mid}
        out = [mid]
        rng.shuffle(same)
        for j in same + win + extra:
            if j not in seen:
                seen.add(j)
                out.append(j)
                if len(out) >= 256:
                    break
        same_cnts.append(min(len(same), 255))
        val_cands[str(mid)] = np.asarray(out, dtype=np.int32)

    np.savez_compressed(DATA_DIR / "val_candidates_timnp500.npz", **val_cands)
    fp_df = pd.DataFrame(fullpool_rows)
    fp_df.to_parquet(EVAL_DIR / "timnp_cv500_fullpool10ppm.parquet", index=False)

    n_tims_specs = int(np.isin(s_mid, timnp_val_mids).dot(s_tims.astype(np.int64)))
    summary = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        n_mols=500,
        n_enveda_np_examples=int(mols.loc[timnp_val_mids, "is_enp"].sum()),
        n_enveda_180_np=int(500 - mols.loc[timnp_val_mids, "is_enp"].sum()),
        n_unique_scaffolds=len(val_scafs),
        n_tims_spectra=n_tims_specs,
        cv_train_mols=int(cv_train_mask.sum()),
        cv_train_paired_xinst_mols=int(len(paired_train_mids)),
        cv_train_paired_xinst_np_mols=paired_train_np,
        median_same_formula_decoys=float(np.median(same_cnts)),
        median_fullpool_10ppm_size=float(np.median(win10_cnts)),
        max_fullpool_10ppm_size=int(np.max(win10_cnts)),
        zero_scaffold_leakage_verified=True,
    )
    (EVAL_DIR / "timnp_cv500_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] TimNP-CV-500 complete in {time.time()-t0:.1f}s:\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
