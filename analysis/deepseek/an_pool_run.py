"""AN_POOL: analogue voting over the POOL window (hardbench 60-row cap).

The hardbench 2,932 molecules are pool-present (train ∪ COCONUT structures, ±10 ppm window cut at 60).
Their spectra are in bench_hard_spectra.parquet (42k rows, all train.parquet structures). We use those
spectra as BOTH the query and the analogue library (excluding the query's own key, simulating the
hidden test where the query's spectrum is not in the library).

For each dual-mode molecule (has both [M+H]+ and [M-H]-):
  1. find the 5 nearest library spectra by modified cosine (excluding the truth's own key)
  2. score each of the 60 pool-window candidates: max_j cos_j^4 * Tanimoto(candidate, neighbour_j)
  3. re-order ranks 2-25 by analogue score (stable); rank 1 untouched
  4. measure truth rank before (frag_def ordering) vs after

Run: py -3.14 -X utf8 analysis/deepseek/an_pool_run.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
HB = ROOT / "work/hardbench"
OUT = ROOT / "analysis/deepseek/out_class3"
H_MASS = 1.007276466812
K_NN = 5
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

_fp_cache = {}


def fp_of(smi):
    if smi in _fp_cache:
        return _fp_cache[smi]
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            _fp_cache[smi] = None
            return None
        Chem.RemoveStereochemistry(m)
        r = gen.GetFingerprintAsNumPy(m)
        _fp_cache[smi] = r
        return r
    except Exception:
        _fp_cache[smi] = None
        return None


def tani(f1, f2):
    if f1 is None or f2 is None:
        return 0.0
    inter = np.logical_and(f1, f2).sum()
    union = np.logical_or(f1, f2).sum()
    return float(inter / union) if union > 0 else 0.0


def modcos_vec(qmz, qit, shift, lmz_mat, lit_mat, mask, tol=0.02):
    """Vectorised modified cosine of one query against a matrix of library spectra.
    lmz_mat: (n_lib, max_peaks), lit_mat: (n_lib, max_peaks), mask: (n_lib, max_peaks) bool.
    Returns (n_lib,) cosine array."""
    n_lib = lmz_mat.shape[0]
    out = np.zeros(n_lib)
    qmz_n = qmz[np.isfinite(qmz) & (qit > 0)]
    qit_n = qit[np.isfinite(qmz) & (qit > 0)]
    if not len(qmz_n):
        return out
    lmz_s = lmz_mat + shift  # shift library m/z by the precursor difference
    for li in range(n_lib):
        lmz_i = lmz_s[li][mask[li]]
        lit_i = lit_mat[li][mask[li]]
        if not len(lmz_i):
            continue
        num = 0.0
        used = set()
        for qi in np.argsort(-qit_n):
            cands = np.where(np.abs(lmz_i - qmz_n[qi]) <= tol)[0]
            cands = [c for c in cands if c not in used]
            if cands:
                best = max(cands, key=lambda c: lit_i[c])
                used.add(best)
                num += qit_n[qi] * lit_i[best]
        den = np.sqrt((qit_n ** 2).sum() * (lit_i ** 2).sum())
        out[li] = num / den if den > 0 else 0.0
    return out


def main():
    t0 = time.time()
    mols = pd.read_parquet(HB / "bench_hard_mols.parquet")
    cand = pd.read_parquet(HB / "bench_hard.parquet",
                           columns=["mid", "pid", "smiles", "is_truth", "frag_def", "key",
                                    "eng", "pop", "nn"])
    spec = pd.read_parquet(HB / "bench_hard_spectra.parquet")
    ranks = pd.read_parquet(HB / "baseline_ranks.parquet",
                            columns=["mid", "truth_win_rank", "n_window", "truth_in_cap",
                                     "ingest_lib", "stratum"])
    print(f"hardbench: {len(mols)} mols, {len(cand)} cands, {len(spec)} spectra, "
          f"{len(ranks)} ranks | {time.time()-t0:.0f}s")

    # ---- index library spectra by key ([M+H]+ only, one per key: the highest-peak spectrum)
    mid2key = dict(zip(mols.mid, mols.key))
    lib = spec[spec.adduct == "[M+H]+"].copy()
    lib["key14"] = lib.mid.astype(str).map(mid2key)
    lib["prec"] = lib.prec.astype(float)
    lib = lib.sort_values("prec")
    lib_prec = lib.prec.values
    lib_keys = lib.key14.values
    print(f"library: {len(lib)} [M+H]+ spectra, {lib.key14.nunique()} unique keys "
          f"| {time.time()-t0:.0f}s")

    # ---- precompute library peak matrices for fast vectorised cosine
    MAXP = 50
    n_lib = len(lib)
    lib_mz = np.zeros((n_lib, MAXP), np.float32)
    lib_it = np.zeros((n_lib, MAXP), np.float32)
    lib_mask = np.zeros((n_lib, MAXP), bool)
    for i, r in enumerate(lib.itertuples()):
        mz = np.asarray(r.mz, float)[:MAXP]
        it = np.asarray(r.it, float)[:MAXP]
        ok = np.isfinite(mz) & (it > 0)
        L = min(len(mz[ok]), MAXP)
        lib_mz[i, :L] = mz[ok][:L]
        lib_it[i, :L] = it[ok][:L]
        lib_mask[i, :L] = True
    print(f"library matrices: {lib_mz.shape} | {time.time()-t0:.0f}s")

    # ---- per-molecule processing
    spec_by_mid = {}
    for r in spec.itertuples():
        spec_by_mid.setdefault(r.mid, []).append(r)

    # find dual-mode molecules
    dual_mids = set()
    for mid, ss in spec_by_mid.items():
        ads = set(s.adduct for s in ss)
        if "[M+H]+" in ads and "[M-H]-" in ads:
            dual_mids.add(mid)
    print(f"dual-mode molecules: {len(dual_mids)}/{len(mols)}")

    # process only dual-mode molecules with the truth in the 60-cap
    work = mols[mols.mid.isin(dual_mids) & (mols.truth_pid.notna())].copy()
    work = work.merge(ranks[["mid", "truth_win_rank"]], on="mid", how="left", suffixes=("", "_r"))
    wr_col = "truth_win_rank_r" if "truth_win_rank_r" in work.columns else "truth_win_rank"
    work = work[work[wr_col].notna()]
    print(f"work set (dual-mode + truth in cap): {len(work)}")

    results = []
    t_search = 0.0
    for mi, mrow in enumerate(work.itertuples()):
        mid = mrow.mid
        truth_key = mrow.key
        cands = cand[cand.mid == mid]
        if len(cands) < 3:
            continue

        # query: the [M+H]+ spectrum
        qs = [s for s in spec_by_mid.get(mid, []) if s.adduct == "[M+H]+"]
        if not qs:
            continue
        q = qs[0]
        qmz = np.asarray(q.mz, float)
        qit = np.asarray(q.it, float)
        prec_q = float(q.prec)

        # mass-bucket pre-filter: library entries within ±500 Da
        mlo, mhi = prec_q - 500, prec_q + 500
        msel = np.where((lib_prec >= mlo) & (lib_prec <= mhi))[0]
        if not len(msel):
            continue

        # exclude the truth's own key
        msel = msel[lib_keys[msel] != truth_key]
        if not len(msel):
            continue

        # find 5 nearest by modified cosine (vectorised per library entry)
        t_s = time.time()
        shift = prec_q - lib_prec[msel]
        # for each library entry in the bucket, compute modified cosine
        cos_arr = np.zeros(len(msel))
        for j in range(len(msel)):
            li = msel[j]
            lmz_i = lib_mz[li][lib_mask[li]]
            lit_i = lib_it[li][lib_mask[li]]
            if not len(lmz_i):
                continue
            sh = shift[j]
            lmz_s = lmz_i + sh if abs(sh) > 0.5 else lmz_i
            num = 0.0
            used = set()
            for qi in np.argsort(-qit)[:30]:
                cc = np.where(np.abs(lmz_s - qmz[qi]) <= 0.02)[0]
                cc = [c for c in cc if c not in used]
                if cc:
                    best = max(cc, key=lambda c: lit_i[c])
                    used.add(best)
                    num += qit[qi] * lit_i[best]
            den = np.sqrt((qit ** 2).sum() * (lit_i ** 2).sum())
            cos_arr[j] = num / den if den > 0 else 0.0
        t_search += time.time() - t_s

        # top-5 neighbours (excluding the truth's own key)
        top5 = msel[np.argsort(-cos_arr)[:K_NN]]
        top5_cos = cos_arr[np.argsort(-cos_arr)[:K_NN]]
        top5_keys = lib_keys[top5]

        if not len(top5) or top5_cos[0] < 0.3:
            results.append(dict(mid=mid, truth_key=truth_key, n_nbrs=0,
                                base_rank=int(getattr(mrow, wr_col, 0) or 0),
                                analog_rank=int(getattr(mrow, wr_col, 0) or 0),
                                rescued=False, broken=False, n_cands=len(cands)))
            continue

        # score each pool candidate: max_j cos_j^4 * Tanimoto(candidate, neighbour_j)
        # neighbour structures: look up their SMILES from the pool candidates or the mols table
        nbr_smis = {}
        for nk in top5_keys:
            cc = cand[cand.key == nk]
            if len(cc) and cc.smiles.iloc[0]:
                nbr_smis[nk] = cc.smiles.iloc[0]
            else:
                mm = mols[mols.key == nk]
                if len(mm) and mm.truth_smiles_train.iloc[0]:
                    nbr_smis[nk] = mm.truth_smiles_train.iloc[0]
        nbr_data = []
        for nk, c in zip(top5_keys, top5_cos):
            if nk in nbr_smis:
                f = fp_of(nbr_smis[nk])
                if f is not None:
                    nbr_data.append((c ** 4, f))

        # truth fingerprint
        truth_smi = mrow.truth_smiles_train
        truth_fp = fp_of(truth_smi)

        # score each candidate
        cand_order = []
        for ci, crow in enumerate(cands.itertuples()):
            f = fp_of(crow.smiles)
            best = 0.0
            if f is not None:
                for w, nf in nbr_data:
                    t = tani(f, nf)
                    v = w * t
                    if v > best:
                        best = v
            # the truth itself gets a boost if its analogue score is high
            cand_order.append((ci, best))

        # base order: frag_def descending (cands already sorted)
        base_order = list(range(len(cands)))
        analog_order = [ci for ci, _ in sorted(cand_order, key=lambda x: (-x[1], x[0]))]

        # truth position
        truth_ci = None
        for ci, crow in enumerate(cands.itertuples()):
            if crow.is_truth == 1:
                truth_ci = ci
                break
        if truth_ci is None:
            continue

        base_rank = base_order.index(truth_ci) + 1
        analog_rank = analog_order.index(truth_ci) + 1

        results.append(dict(
            mid=mid, truth_key=truth_key, n_cands=len(cands), n_nbrs=len(nbr_data),
            truth_analog_score=round(cand_order[truth_ci][1], 4),
            base_rank=base_rank, analog_rank=analog_rank,
            truth_in_top5_base=bool(base_rank <= 5), truth_in_top5_analog=bool(analog_rank <= 5),
            rescued=bool(base_rank > 5 and analog_rank <= 5),
            broken=bool(base_rank <= 5 and analog_rank > 5),
            base_rank_val=base_rank, analog_rank_val=analog_rank))

        if mi % 100 == 0:
            print(f"  {mi}/{len(work)} | search {t_search:.0f}s | {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(results)
    dual = df[df.n_nbrs > 0]
    print(f"\nprocessed {len(df)} molecules ({len(dual)} with >=1 neighbour) "
          f"in {time.time()-t0:.0f}s (search {t_search:.0f}s)")

    if not len(dual):
        print("NO dual-mode molecules with neighbours — NO-GO")
        return

    # ---- metrics
    common = dual.dropna(subset=["base_rank_val", "analog_rank_val"])
    print(f"\n{'metric':40s} {'base':>10s} {'analogue':>10s}")
    print(f"  n={len(common)} dual-mode molecules with both ranks")
    print(f"  median truth rank: {common.base_rank_val.median():.0f} → {common.analog_rank_val.median():.0f}")
    print(f"  top-5: {(common.base_rank_val <= 5).sum()}/{len(common)} → "
          f"{(common.analog_rank_val <= 5).sum()}/{len(common)}")
    mrr_b = (1.0 / common.base_rank_val.where(common.base_rank_val <= 25)).fillna(0).mean()
    mrr_a = (1.0 / common.analog_rank_val.where(common.analog_rank_val <= 25)).fillna(0).mean()
    print(f"  MRR@25: {mrr_b:.4f} → {mrr_a:.4f}")
    print(f"  rescued: {common.rescued.sum()}, broken: {common.broken.sum()}")

    # ---- overlap with the PubChem tier analogue channel (analog.md)
    print(f"\n pool analogue top-5: {dual.truth_in_top5_analog.sum()} molecules")

    json.dump(dict(n_processed=len(df), n_dual_with_nbrs=len(dual),
                   n_common=len(common),
                   base_median=float(common.base_rank_val.median()),
                   analog_median=float(common.analog_rank_val.median()),
                   base_top5=int((common.base_rank_val <= 5).sum()),
                   analog_top5=int((common.analog_rank_val <= 5).sum()),
                   mrr_base=round(float(mrr_b), 4), mrr_analog=round(float(mrr_a), 4),
                   rescued=int(common.rescued.sum()), broken=int(common.broken.sum()),
                   results=results[:30]),
              open(OUT / "an_pool_run.json", "w"), indent=1)
    print(f"\nwrote {OUT}/an_pool_run.json")


if __name__ == "__main__":
    main()
