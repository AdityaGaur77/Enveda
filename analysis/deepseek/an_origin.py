"""AN-ORIGIN: exact enveda-180 neighbourhood scores on the frozen analogue bench.

Stages (all outputs under analysis/deepseek/work/an_origin):
  py -3.14 -X utf8 analysis/deepseek/an_origin.py build
  py -3.14 -X utf8 analysis/deepseek/an_origin.py smoke
  py -3.14 -X utf8 analysis/deepseek/an_origin.py bench --workers 6
  py -3.14 -X utf8 analysis/deepseek/an_origin.py summarize

Origin references are unique train.parquet inchikey14 values from ingest_lib=enveda-180.
The exact top five Morgan-r2/2048 Tanimotos are found with a sparse inverted index:
only references sharing a fingerprint bit are visited, and zero-intersection references
have Tanimoto zero. No approximate neighbour search or fitted reranker is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "work"
OUT = WORK / "an_origin"
POS = (2, 4, 6, 8, 10)
KNN = 5
sys.path.insert(0, str(HERE))
import an_np as nparm  # noqa: E402
from analog_variants import dedup_order  # noqa: E402

_O: dict = {}


def write_json(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def build() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles", "ingest_lib"],
                          filters=[("ingest_lib", "==", "enveda-180")])
    src["inchikey14"] = src.inchikey14.astype(str)
    src["normalized_smiles"] = src.normalized_smiles.astype(str)
    src = src[(src.inchikey14.str.len() == 14) & src.normalized_smiles.ne("") &
              src.normalized_smiles.ne("None") & src.normalized_smiles.ne("nan")]
    pairs = src[["inchikey14", "normalized_smiles"]].drop_duplicates()
    conflict = int((pairs.groupby("inchikey14").size() > 1).sum())
    # One deterministic structure per raw key: most frequent deposit representation, lexical tie-break.
    freq = src.groupby(["inchikey14", "normalized_smiles"], sort=False).size().rename("n").reset_index()
    freq = freq.sort_values(["inchikey14", "n", "normalized_smiles"], ascending=[True, False, True])
    lib = freq.drop_duplicates("inchikey14").sort_values("inchikey14").reset_index(drop=True)
    print("source rows", len(src), "unique keys", len(lib), "keys with >1 SMILES", conflict,
          "elapsed", round(time.time() - t0, 1), flush=True)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_offsets = [0]
    fp_bits: list[np.ndarray] = []
    postings: list[list[int]] = [[] for _ in range(2048)]
    counts = np.zeros(len(lib), np.int32)
    valid = np.zeros(len(lib), bool)
    kept_rows = []
    dropped = 0
    for i, row in enumerate(lib.itertuples(index=False)):
        try:
            mol = Chem.MolFromSmiles(str(row.normalized_smiles))
            if mol is None:
                raise ValueError("invalid SMILES")
            Chem.RemoveStereochemistry(mol)
            bits = np.flatnonzero(gen.GetFingerprintAsNumPy(mol)).astype(np.uint16)
        except Exception:
            dropped += 1
            bits = np.empty(0, np.uint16)
            fp_offsets.append(fp_offsets[-1])
            fp_bits.append(bits)
            continue
        valid[i] = True
        counts[i] = len(bits)
        fp_offsets.append(fp_offsets[-1] + len(bits))
        fp_bits.append(bits)
        for b in bits:
            postings[int(b)].append(i)
        kept_rows.append((str(row.inchikey14), str(row.normalized_smiles)))
        if (i + 1) % 25000 == 0:
            print("fingerprints", i + 1, "elapsed", round(time.time() - t0, 1), flush=True)

    # Invalid structures are removed from the reference set, not represented by an all-zero FP.
    keep_idx = np.flatnonzero(valid)
    remap = np.full(len(lib), -1, np.int32)
    remap[keep_idx] = np.arange(len(keep_idx), dtype=np.int32)
    old_counts = counts
    counts = counts[keep_idx]
    old_fp_offsets = np.asarray(fp_offsets, np.int64)
    old_fp_bits = np.concatenate(fp_bits) if fp_bits else np.empty(0, np.uint16)
    new_offsets = [0]
    new_bits = []
    for old_i in keep_idx:
        bits = old_fp_bits[old_fp_offsets[old_i]:old_fp_offsets[old_i + 1]]
        new_bits.append(bits)
        new_offsets.append(new_offsets[-1] + len(bits))
    post_offsets = [0]
    post_ids = []
    for b in range(2048):
        if postings[b]:
            ids = np.asarray(postings[b], dtype=np.int32)
            ids = remap[ids]
            ids = ids[ids >= 0]
            ids = np.sort(ids).astype(np.int32)
        else:
            ids = np.empty(0, np.int32)
        post_ids.append(ids)
        post_offsets.append(post_offsets[-1] + len(ids))
    keys = lib.inchikey14.to_numpy()[keep_idx].astype("U14")
    smiles = lib.normalized_smiles.to_numpy()[keep_idx]
    payload = dict(keys=keys, counts=counts,
                   fp_offsets=np.asarray(new_offsets, np.int64),
                   fp_bits=np.concatenate(new_bits).astype(np.uint16),
                   post_offsets=np.asarray(post_offsets, np.int64),
                   post_ids=np.concatenate(post_ids).astype(np.int32))
    np.savez(OUT / "library.npz", **payload)
    pd.DataFrame({"inchikey14": keys, "smiles": smiles}).to_parquet(OUT / "library_smiles.parquet", index=False)
    meta = dict(source_rows=int(len(src)), unique_raw_keys=int(len(lib)), valid_keys=int(len(keys)),
                invalid_dropped=int(dropped), keys_with_multiple_smiles=conflict,
                fingerprint="RDKit Morgan radius=2 fpSize=2048; stereochemistry removed",
                total_fingerprint_bits=int(payload["fp_bits"].size),
                median_bits_per_key=float(np.median(counts)),
                salt_dot_key_fraction=float(np.mean(np.char.find(smiles.astype(str), ".") >= 0)),
                wall_secs=time.time() - t0)
    write_json("build.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


def _load_library() -> None:
    z = np.load(OUT / "library.npz")
    for name in ("keys", "counts", "fp_offsets", "fp_bits", "post_offsets", "post_ids"):
        _O[name] = z[name]
    _O["key_to_idx"] = {str(k): i for i, k in enumerate(_O["keys"])}


def _top5_numba():
    from numba import njit

    @njit(cache=True)
    def top5(E, ok, lib_counts, post_offsets, post_ids, allowed_primary, allowed_cut):
        n, nbits = E.shape
        nlib = len(lib_counts)
        maxwork = 1
        for i in range(n):
            if not ok[i]:
                continue
            work = 0
            for b in range(nbits):
                if E[i, b]:
                    work += post_offsets[b + 1] - post_offsets[b]
            if work > maxwork:
                maxwork = work
        # uint16 is exact for a 2048-bit intersection and keeps the hot counter array in cache.
        counts = np.zeros(nlib, np.uint16)
        touched = np.empty(maxwork, np.int32)
        primary = np.zeros((n, 5), np.float64)
        cut = np.zeros((n, 5), np.float64)
        for i in range(n):
            if not ok[i]:
                primary[i, :] = -np.inf
                cut[i, :] = -np.inf
                continue
            nt = 0
            acount = 0
            for b in range(nbits):
                if E[i, b]:
                    acount += 1
                    for p in range(post_offsets[b], post_offsets[b + 1]):
                        j = post_ids[p]
                        if counts[j] == 0:
                            touched[nt] = j
                            nt += 1
                        counts[j] += 1
            for t in range(nt):
                j = touched[t]
                inter = counts[j]
                sim = inter / (acount + lib_counts[j] - inter)
                if allowed_primary[j]:
                    if sim > primary[i, 4]:
                        primary[i, 4] = sim
                        for a in range(3, -1, -1):
                            if primary[i, a] < primary[i, a + 1]:
                                tmp = primary[i, a]
                                primary[i, a] = primary[i, a + 1]
                                primary[i, a + 1] = tmp
                if allowed_cut[j]:
                    if sim > cut[i, 4]:
                        cut[i, 4] = sim
                        for a in range(3, -1, -1):
                            if cut[i, a] < cut[i, a + 1]:
                                tmp = cut[i, a]
                                cut[i, a] = cut[i, a + 1]
                                cut[i, a + 1] = tmp
            for t in range(nt):
                counts[touched[t]] = 0
        return primary, cut

    return top5


def _truth_similarities(E_row, ok) -> np.ndarray:
    sims = np.zeros(len(_O["counts"]), np.float64)
    if not ok:
        return sims
    counts = np.zeros(len(_O["counts"]), np.int32)
    acount = int(E_row.sum())
    for b in np.flatnonzero(E_row):
        ids = _O["post_ids"][_O["post_offsets"][b]:_O["post_offsets"][b + 1]]
        counts[ids] += 1
    touched = np.flatnonzero(counts)
    sims[touched] = counts[touched] / (acount + _O["counts"][touched] - counts[touched])
    return sims


def _rank_sum_score(analog, origin, keys, valid):
    """Unweighted sum of average within-key ranks; smaller rank sum sorts first."""
    from scipy.stats import rankdata

    out = np.full(len(keys), -np.inf, np.float64)
    best_a, best_o = {}, {}
    for i, key in enumerate(keys):
        if not valid[i] or not np.isfinite(analog[i]) or not np.isfinite(origin[i]):
            continue
        best_a[key] = max(best_a.get(key, -np.inf), float(analog[i]))
        best_o[key] = max(best_o.get(key, -np.inf), float(origin[i]))
    if not best_a:
        return out
    uk = sorted(best_a)
    ra = rankdata(-np.asarray([best_a[k] for k in uk]), method="average")
    ro = rankdata(-np.asarray([best_o[k] for k in uk]), method="average")
    combined = dict(zip(uk, -(ra + ro)))
    for i, key in enumerate(keys):
        if key in combined:
            out[i] = combined[key]
    return out


def _add_arm(out, name, score, keys, truth, base_order):
    nparm._add_bench_arm(out, name, score, keys, truth, base_order)


def _base25_rank(score, keys, base_order, truth, reverse=False):
    best = {}
    for i, key in enumerate(keys):
        if np.isfinite(score[i]):
            best[key] = max(best.get(key, -np.inf), float(score[i]))
    # Explicit two-direction sorts keep missing scores out of numerical comparisons.
    if not reverse:
        ordered = sorted(base_order, key=lambda k: (-best.get(k, -np.inf), k))
    else:
        ordered = sorted(base_order, key=lambda k: (best.get(k, np.inf), k))
    return ordered.index(truth) + 1 if truth in ordered else None


def bench_job(task):
    t0 = time.time()
    key, sanpier, truth_smiles, mass, spectra, warm, cold = task
    rows, keys, E, ok, np_raw, raw0, hal, noo = nparm._prepare_window(mass)
    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=len(keys))
    model = nparm._model_scores(spectra, E, ok)
    full_base = dedup_order(keys, model)
    base_order = full_base[:25]
    out = dict(key=key, n_rows=len(keys), n_unique=len(set(keys)),
               rank_model=full_base.index(key) + 1,
               rank_model_exact=base_order.index(key) + 1 if key in base_order else None,
               error="")

    # Truth near-duplicates are measured, never used to raise a candidate's score.
    from rdkit import Chem
    gen = nparm._S["gen"]
    tmol = Chem.MolFromSmiles(str(truth_smiles))
    if tmol is None:
        raise ValueError("invalid truth SMILES for " + key)
    Chem.RemoveStereochemistry(tmol)
    truth_fp = gen.GetFingerprintAsNumPy(tmol)
    tsim = _truth_similarities(truth_fp, True)
    own_idx = {_O["key_to_idx"][k] for k in (key, sanpier) if k in _O["key_to_idx"]}
    unit_tanimoto = tsim >= 1.0 - 1e-12
    # Uncut removes only the query's raw/canonical own key. The conservative arm additionally
    # removes every reference at >=0.95, including any non-key structural aliases.
    allowed_primary = np.ones(len(tsim), dtype=bool)
    if own_idx:
        allowed_primary[list(own_idx)] = False
    allowed_cut = allowed_primary & (tsim < 0.95 - 1e-12)
    out["reference_audit"] = dict(own_key_indices=len(own_idx),
                                  unit_tanimoto_references=int(unit_tanimoto.sum()),
                                  near_095_removed=int((allowed_primary & ~allowed_cut).sum()),
                                  primary_references=int(allowed_primary.sum()),
                                  cut_references=int(allowed_cut.sum()))
    primary, cut = _O["top5"](E.astype(np.uint8), ok, _O["counts"], _O["post_offsets"], _O["post_ids"],
                              allowed_primary, allowed_cut)
    origins = {}
    for label, values in (("uncut", primary), ("cut", cut)):
        origins["max_" + label] = values[:, 0]
        origins["density_" + label] = values.mean(axis=1)
    tidx = keys.index(key)
    out["truth_origin"] = {name: float(value[tidx]) for name, value in origins.items()}
    out["origin_membership"] = {label: float(np.mean(values[ok, 0] >= 1.0 - 1e-12))
                                for label, values in (("uncut", primary), ("cut", cut))}
    finite_np = ok & np.isfinite(np_raw)
    out["origin_np_spearman"] = {}
    from scipy.stats import spearmanr
    for name, value in origins.items():
        mask = finite_np & np.isfinite(value)
        out["origin_np_spearman"][name] = (float(spearmanr(np_raw[mask], value[mask]).statistic)
                                                if mask.sum() > 2 else None)

    # Pure tier arms. The cut is the conservative endpoint; uncut is the requested sensitivity.
    for name, value in origins.items():
        out["rank_origin_" + name] = nparm._rank(value, keys, key)
    # Diagnostic only: separates continuous neighbourhood density from plain source membership.
    for label, values in (("uncut", primary), ("cut", cut)):
        membership = np.where(ok, (values[:, 0] >= 1.0 - 1e-12).astype(np.float64), -np.inf)
        out["rank_origin_membership_" + label] = nparm._rank(membership, keys, key)
    for direction in ("promote", "reverse"):
        for name in ("max_cut", "density_cut"):
            value = origins[name]
            out[f"rank_base25_{direction}_{name}"] = _base25_rank(value, keys, base_order, key,
                                                                    reverse=direction == "reverse")

    for scenario, analogs in (("warm", warm), ("cold", cold)):
        analog, n_anchor = nparm._analog_score(E, ok, analogs)
        out[scenario + "_n_analog"] = n_anchor
        _add_arm(out, scenario + "_shipped", analog, keys, key, base_order)
        for origin_name in ("max_cut", "density_cut", "max_uncut", "density_uncut"):
            origin = origins[origin_name]
            product = np.where(np.isfinite(analog) & np.isfinite(origin), analog * origin, -np.inf)
            _add_arm(out, scenario + "_product_" + origin_name, product, keys, key, base_order)
            rank_sum = _rank_sum_score(analog, origin, keys, ok)
            _add_arm(out, scenario + "_ranksum_" + origin_name, rank_sum, keys, key, base_order)
    out["secs"] = round(time.time() - t0, 2)
    print("origin", key, len(rows), out["warm_n_analog"], out["cold_n_analog"], out["secs"], flush=True)
    return out


def _init_bench():
    nparm._init_scorer(True)
    _load_library()
    _O["top5"] = _top5_numba()


def bench(workers: int, limit: int = 0) -> None:
    pop = nparm._truth_table()
    if limit:
        pop = pop.iloc[:limit].copy()
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[cols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    spectra = {}
    for r in sp.itertuples(index=False):
        spectra.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    warm, audit_warm = nparm._neighbors_by_key(pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet"),
                                                nparm._truth_table(), "warm")
    cold, audit_cold = nparm._neighbors_by_key(pd.read_parquet(WORK / "an_cold_enveda_neighbors.parquet"),
                                                nparm._truth_table(), "cold")
    tasks = [(str(r.key), str(r.sanpier_key), str(r.smiles), float(r.mass), spectra[str(r.key)],
              warm.get(str(r.key), []), cold.get(str(r.key), [])) for r in pop.itertuples(index=False)]
    print("origin tasks", len(tasks), "workers", workers, flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(workers, initializer=_init_bench) as pool:
        rows = pool.map(bench_job, tasks, chunksize=1)
    errors = [r for r in rows if r.get("error")]
    if errors:
        raise RuntimeError("origin bench errors: %r" % errors)
    write_json("bench_partial.json" if limit else "bench.json",
               dict(n_tasks=len(rows), workers=workers, wall_secs=time.time() - t0,
                    neighbour_exclusion_audit=[audit_warm, audit_cold], rows=rows))
    print("origin bench wall", round(time.time() - t0, 1), flush=True)


def smoke() -> None:
    """Exactness check against RDKit BulkTanimoto on real tier rows, plus one full query."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _load_library()
    _O["top5"] = _top5_numba()
    nparm._init_scorer(False)
    pop = nparm._truth_table().iloc[0]
    rows, keys, E, ok, np_raw, raw0, hal, noo = nparm._prepare_window(float(pop.mass))
    allowed = np.ones(len(_O["counts"]), bool)
    if str(pop.key) in _O["key_to_idx"]:
        allowed[_O["key_to_idx"][str(pop.key)]] = False
    primary, cut = _O["top5"](E.astype(np.uint8), ok, _O["counts"], _O["post_offsets"], _O["post_ids"],
                              allowed, allowed)
    # Reconstruct RDKit vectors from the frozen per-reference on-bit arrays.
    libfps = []
    for i in range(len(_O["counts"])):
        bits = _O["fp_bits"][_O["fp_offsets"][i]:_O["fp_offsets"][i + 1]]
        bv = DataStructs.ExplicitBitVect(2048)
        for b in bits:
            bv.SetBit(int(b))
        libfps.append(bv)
    check_idx = np.flatnonzero(ok)[:12]
    max_abs = 0.0
    for i in check_idx:
        bv = DataStructs.ExplicitBitVect(2048)
        for b in np.flatnonzero(E[i]):
            bv.SetBit(int(b))
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(bv, libfps))
        sims[~allowed] = -1.0
        expected = np.sort(sims)[-5:][::-1]
        max_abs = max(max_abs, float(np.max(np.abs(expected - primary[i, :5]))))
    assert max_abs < 1e-12, max_abs
    print("SMOKE_OK rows", len(rows), "RDKit comparisons", len(check_idx) * len(libfps),
          "max_abs_top5_error", max_abs, flush=True)


def rr25(rank) -> float:
    return nparm.rr25(rank)


def metrics(rows, rank_key, subset=None):
    use = rows if subset is None else [r for r, keep in zip(rows, subset) if keep]
    ranks = pd.to_numeric(pd.Series([r.get(rank_key) for r in use]), errors="coerce")
    values = np.asarray([rr25(r) for r in ranks], np.float64)
    return dict(n=len(use), n_ranked=int(ranks.notna().sum()),
                median_rank=float(ranks.median()) if ranks.notna().any() else None,
                top1=float((ranks == 1).mean()) if len(ranks) else None,
                top5=float((ranks <= 5).mean()) if len(ranks) else None,
                top25=float((ranks <= 25).mean()) if len(ranks) else None,
                mrr25=float(values.mean()) if len(values) else None,
                legacy_mrr5=float(np.mean([nparm.legacy_mrr5(r) for r in ranks])) if len(ranks) else None)


def paired(rows, arm, base, kind="exact", subset=None, n_boot=4000, seed=23):
    use = rows if subset is None else [r for r, keep in zip(rows, subset) if keep]
    def value(row, prefix):
        if kind == "reorder":
            # Reordered base-25 arms have no `_exact` suffix; the model control does.
            suffix = "_exact" if prefix == "model" else ""
        else:
            suffix = {"exact": "_exact", "pure": "", "slot": "_slot"}[kind]
        return rr25(row.get("rank_" + prefix + suffix))
    a = np.asarray([value(r, arm) for r in use])
    b = np.asarray([value(r, base) for r in use])
    delta = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(use), (n_boot, len(use)))
    boot = delta[idx].mean(axis=1)
    return dict(mean=float(delta.mean()), lo95=float(np.quantile(boot, .025)),
                hi95=float(np.quantile(boot, .975)), p_le0=float((boot <= 0).mean()),
                improved=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                unchanged=int((delta == 0).sum()), n=len(use))


def summarize() -> None:
    data = read_json("bench.json")
    rows = data["rows"]
    absent = [r["rank_model"] > 25 for r in rows]
    inbase = [not x for x in absent]
    result = dict(n_tasks=len(rows), bootstrap=dict(draws=4000, seed=23, unit="query, paired"),
                  runtime_secs=data["wall_secs"], pure={}, combined={}, reverse={}, diagnostics={})
    for name in ("max_cut", "density_cut", "max_uncut", "density_uncut", "membership_cut", "membership_uncut"):
        arm = "origin_" + name
        result["pure"][arm] = dict(all=metrics(rows, "rank_" + arm),
                                   absent=metrics(rows, "rank_" + arm, absent),
                                   delta_vs_shipped=paired(rows, arm, "warm_shipped", "pure"))
    for scenario in ("warm", "cold"):
        base = scenario + "_shipped"
        result["combined"][scenario] = dict(baseline=dict(pure=metrics(rows, "rank_" + base),
                                             absent_pure=metrics(rows, "rank_" + base, absent),
                                             exact=metrics(rows, "rank_" + base + "_exact"),
                                             absent_exact=metrics(rows, "rank_" + base + "_exact", absent),
                                             slot=metrics(rows, "rank_" + base + "_slot")), arms={})
        for method in ("product", "ranksum"):
            for origin in ("max_cut", "density_cut", "max_uncut", "density_uncut"):
                arm = f"{scenario}_{method}_{origin}"
                result["combined"][scenario]["arms"][arm] = dict(
                    pure=metrics(rows, "rank_" + arm), exact=metrics(rows, "rank_" + arm + "_exact"),
                    absent_exact=metrics(rows, "rank_" + arm + "_exact", absent),
                    slot=metrics(rows, "rank_" + arm + "_slot"),
                    delta_exact=paired(rows, arm, base, "exact"),
                    delta_pure=paired(rows, arm, base, "pure"),
                    delta_slot=paired(rows, arm, base, "slot"))
    for direction in ("promote", "reverse"):
        for origin in ("max_cut", "density_cut"):
            arm = f"base25_{direction}_{origin}"
            result["reverse"][arm] = dict(all=metrics(rows, "rank_" + arm),
                                           inbase=metrics(rows, "rank_" + arm, inbase),
                                           delta_all=paired(rows, arm, "model", "reorder"),
                                           delta_inbase=paired(rows, arm, "model", "reorder", inbase))
    result["diagnostics"] = dict(
        reference_exclusions={name: {k: sum(r["reference_audit"][k] for r in rows)
                                     for k in rows[0]["reference_audit"]} for name in ["all_queries"]},
        membership={label: float(np.mean([r["origin_membership"][label] for r in rows]))
                    for label in ("uncut", "cut")},
        origin_np_spearman={name: pd.Series([r["origin_np_spearman"][name] for r in rows], dtype=float).describe().to_dict()
                            for name in ("max_cut", "density_cut", "max_uncut", "density_uncut")},
        truth_origin={name: pd.Series([r["truth_origin"][name] for r in rows], dtype=float).quantile(
            [0, .1, .25, .5, .75, .9, 1]).to_dict()
                      for name in ("max_cut", "density_cut", "max_uncut", "density_uncut")},
        absent_queries=int(sum(absent)), inbase_queries=int(sum(inbase)))
    result["baseline_reconciliation"] = dict(
        expected_warm_pure_legacy_mrr5=0.21841666666666668,
        observed_warm_pure_legacy_mrr5=result["combined"]["warm"]["baseline"]["pure"]["legacy_mrr5"],
        expected_warm_exact_legacy_mrr5=0.10666666666666666,
        observed_warm_exact_legacy_mrr5=result["combined"]["warm"]["baseline"]["exact"]["legacy_mrr5"],
        expected_model_mrr25=0.030157185206098253,
        observed_model_mrr25=metrics(rows, "rank_model")["mrr25"])
    for a, b in (("expected_warm_pure_legacy_mrr5", "observed_warm_pure_legacy_mrr5"),
                 ("expected_warm_exact_legacy_mrr5", "observed_warm_exact_legacy_mrr5"),
                 ("expected_model_mrr25", "observed_model_mrr25")):
        assert abs(result["baseline_reconciliation"][a] - result["baseline_reconciliation"][b]) < 1e-10
    write_json("results.json", result)
    print(json.dumps(result["baseline_reconciliation"], indent=2))
    for scenario, block in result["combined"].items():
        print("\n", scenario, "baseline exact", block["baseline"]["exact"]["mrr25"])
        for name, arm in block["arms"].items():
            d = arm["delta_exact"]
            print(name, "pure", round(arm["pure"]["mrr25"], 6), "exact", round(arm["exact"]["mrr25"], 6),
                  "delta", round(d["mean"], 6), "CI", [round(d["lo95"], 6), round(d["hi95"], 6)])
    print("\nSaved", OUT / "results.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    sub.add_parser("smoke")
    p = sub.add_parser("bench")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.command == "build":
        build()
    elif args.command == "smoke":
        smoke()
    elif args.command == "bench":
        bench(args.workers, args.limit)
    else:
        summarize()


if __name__ == "__main__":
    main()
