"""AN-NP: leak-free NP-likeness reweighting of the shipped analogue tier vote.

Local-only experiment. All outputs are below analysis/deepseek/work/an_np/.

Stages (run in this order):
  py -3.14 -X utf8 analysis/deepseek/an_np.py prepare --n-cal 160
  py -3.14 -X utf8 analysis/deepseek/an_np.py calibrate --workers 6
  py -3.14 -X utf8 analysis/deepseek/an_np.py bench --workers 6
  py -3.14 -X utf8 analysis/deepseek/an_np.py summarize

The calibration queries are other timsTOF class-3 rows, disjoint from all 100
big_depth queries at raw and canonical metric keys. The deployed neighbour
lists are the same files used by an_cold.md / an_var.md. The exponent is chosen
on calibration MRR@25 only. Bench warm and cold are scored once for every
pre-registered exponent; only the calibration-selected exponent and the fixed
alpha=1 sensitivity are decision arms.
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
OUT = WORK / "an_np"
ALPHAS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
POS = (2, 4, 6, 8, 10)
POW = 4.0
HALOGENS = {9, 17, 35, 53}
_S: dict = {}

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
import analog_bench as ab  # noqa: E402
from analog_variants import dedup_order, merged_rank  # noqa: E402
from f47 import canonicalize_smiles_to_ik14, metric_identity  # noqa: E402


def tag(alpha: float) -> str:
    return ("%g" % float(alpha)).replace(".", "p")


def rr25(rank) -> float:
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 / r if math.isfinite(r) and 1.0 <= r <= 25.0 else 0.0


def legacy_mrr5(rank) -> float:
    """The an_var.md arithmetic, retained only for baseline reconciliation."""
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 / (2.0 * r) if math.isfinite(r) and 1.0 <= r <= 5.0 else 0.0


def write_json(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _truth_table() -> pd.DataFrame:
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    alias = pd.read_csv(HERE / "big_depth_alias_keys.csv", dtype=str)
    alias["mass"] = pd.to_numeric(alias.mass)
    smi = dict(zip(alias.key.astype(str), alias.smi.astype(str)))
    pop = pop.copy()
    pop["key"] = pop.key.astype(str)
    pop["sanpier_key"] = pop.sanpier_key.astype(str)
    pop["smiles"] = pop.key.map(smi)
    if pop.smiles.isna().any():
        raise RuntimeError("missing bench truth SMILES")
    return pop


def prepare(n_cal: int, seed: int) -> None:
    """Build deployed-rule neighbours for separate class-3 calibration queries."""
    from analog_deployed import notebook_nnet

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pop = _truth_table()
    bench_raw = set(pop.key)
    bench_san = set(pop.sanpier_key)
    alias = pd.read_csv(HERE / "big_depth_alias_keys.csv", dtype=str)
    alias["mass"] = pd.to_numeric(alias.mass)
    alias = alias.drop_duplicates("key").copy()
    alias["key"] = alias.key.astype(str)
    alias["sanpier_key"] = alias.sanpier_key.astype(str)
    eligible_meta = alias[~alias.key.isin(bench_raw) & ~alias.sanpier_key.isin(bench_san)].copy()
    eligible = set(eligible_meta.key)
    print("calibration metadata", len(eligible), "bench exclusions", len(bench_raw), len(bench_san), flush=True)

    ns = notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05
    ns["_NNET_LIB_BATCH"] = 16384
    library, structures = ns["load_library"](ROOT / "data/train.parquet")
    print("library", {a: int(len(library[a]["prec"])) for a in library}, "structures", len(structures),
          "seconds", round(time.time() - t0, 1), flush=True)

    by_key: dict[str, list] = {}
    for adduct, lib in library.items():
        for j, ik in enumerate(lib["ik"].astype(str)):
            if ik in eligible and ik in structures:
                by_key.setdefault(ik, []).append((adduct, j))
    pool = sorted(by_key)
    rng = np.random.default_rng(seed)
    selected = sorted(rng.choice(pool, min(int(n_cal), len(pool)), replace=False).tolist())
    print("selected", len(selected), "of", len(pool), "eligible with deployed spectra", flush=True)

    spectra = {}
    for ik in selected:
        for adduct, j in by_key[ik]:
            lib = library[adduct]
            lo, hi = int(lib["ptr"][j]), int(lib["ptr"][j + 1])
            spectra.setdefault(ik, {})[adduct] = (
                lib["bins"][lo:hi] / 100.0,
                lib["amp"][lo:hi],
                float(lib["prec"][j]),
            )
    raw = ns["library_raw_edges"](spectra, library)
    edges = ns["select_library_edges"](raw, k=50)
    print("raw edges", len(raw), "edge queries", len(edges), "seconds", round(time.time() - t0, 1), flush=True)

    meta = eligible_meta.set_index("key")
    rows = []
    drops = dict(raw_self=0, own_canonical=0, own_metric=0, bench_raw=0, bench_canonical=0)
    for q in selected:
        san = str(meta.loc[q, "sanpier_key"])
        own_metric = metric_identity(structures[q])
        kept = 0
        for ik, cos, dprec, qprec, lprec in edges.get(q, []):
            smi = structures.get(str(ik))
            if not smi:
                continue
            ik = str(ik)
            if ik == q:
                drops["raw_self"] += 1
                continue
            if ik in bench_raw:
                drops["bench_raw"] += 1
                continue
            ck = canonicalize_smiles_to_ik14(smi)
            if ck == san:
                drops["own_canonical"] += 1
                continue
            if ck in bench_san:
                drops["bench_canonical"] += 1
                continue
            if own_metric is not None and metric_identity(smi) == own_metric:
                drops["own_metric"] += 1
                continue
            rows.append(dict(key=q, sanpier_key=san, prank=kept + 1, libkey=ik,
                             modcos=float(cos), delta=float(dprec), smiles=str(smi)))
            kept += 1
            if kept >= 5:
                break
    nb = pd.DataFrame(rows)
    nb.to_parquet(OUT / "calibration_neighbors.parquet", index=False)
    cal = meta.loc[selected].reset_index()[["key", "sanpier_key", "mass", "smi"]]
    cal = cal.rename(columns={"smi": "smiles"})
    cal.to_parquet(OUT / "calibration_population.parquet", index=False)

    src = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "ingest_lib"],
                          filters=[("inchikey14", "in", selected)])
    src["inchikey14"] = src.inchikey14.astype(str)
    source_by_key = src.drop_duplicates("inchikey14").ingest_lib.astype(str).value_counts().to_dict()
    payload = dict(n_selected=len(selected), n_pool=len(pool), seed=seed, raw_edges=len(raw),
                   neighbour_rows=len(nb), queries_with_neighbours=int(nb.key.nunique() if len(nb) else 0),
                   drops=drops, calibration_sources_first_deposit=source_by_key,
                   library_entries={a: int(len(library[a]["prec"])) for a in library},
                   wall_secs=time.time() - t0)
    write_json("prepare.json", payload)
    print(json.dumps(payload, indent=2, default=str), flush=True)


def _init_scorer(with_model: bool) -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import RDConfig, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    if with_model:
        ab._init()
    _S["Chem"] = Chem
    _S["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _S["mass"] = np.load(ab.PC / "pc_mass.npy", mmap_mode="r")
    _S["off"] = np.load(ab.PC / "pc_off.npy", mmap_mode="r")
    _S["buf"] = np.load(ab.PC / "pc_smiles.npy", mmap_mode="r")
    _S["ik"] = np.load(ab.POP / "pc_ik14.npy", mmap_mode="r")
    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer

    _S["np_module"] = npscorer
    _S["np_model"] = npscorer.readNPModel()


def _window(target: float):
    mass, off, buf = _S["mass"], _S["off"], _S["buf"]
    tol = float(target) * ab.PPM * 1e-6
    lo = int(np.searchsorted(mass, float(target) - tol, "left"))
    hi = int(np.searchsorted(mass, float(target) + tol, "right"))
    if hi <= lo:
        return [], lo, hi
    offsets = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[offsets[0]:offsets[-1]])
    base = offsets[0]
    return [raw[offsets[i] - base:offsets[i + 1] - base].decode("ascii", "ignore")
            for i in range(hi - lo)], lo, hi


def _prepare_window(mass: float):
    rows, lo, hi = _window(float(mass))
    n = len(rows)
    keys = [_S["ik"][lo + i].decode("ascii", "ignore") for i in range(n)]
    E = np.zeros((n, 2048), np.float32)
    ok = np.zeros(n, bool)
    np_raw = np.full(n, np.nan, np.float64)
    halogen = np.zeros(n, bool)
    no_oxygen = np.zeros(n, bool)
    Chem, gen = _S["Chem"], _S["gen"]
    for i, smi in enumerate(rows):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            np_raw[i] = float(_S["np_module"].scoreMol(mol, _S["np_model"]))
        except Exception:
            pass
        halogen[i] = any(a.GetAtomicNum() in HALOGENS for a in mol.GetAtoms())
        no_oxygen[i] = not any(a.GetAtomicNum() == 8 for a in mol.GetAtoms())
        try:
            Chem.RemoveStereochemistry(mol)
            E[i] = gen.GetFingerprintAsNumPy(mol)
            ok[i] = True
        except Exception:
            ok[i] = False
    # exp(alpha * raw) is neutral at the project's established NP_Score=0 cutoff.
    # Failed NP scores get factor 1, never an invented penalty.
    raw0 = np.where(np.isfinite(np_raw), np_raw, 0.0)
    return rows, keys, E, ok, np_raw, raw0, halogen, no_oxygen


def _analog_score(E, ok, analogs):
    n = E.shape[0]
    Chem, gen = _S["Chem"], _S["gen"]
    fps, weights = [], []
    for smi, modcos in analogs[:5]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            fps.append(gen.GetFingerprintAsNumPy(mol))
            weights.append(max(0.0, float(modcos)) ** POW)
        except Exception:
            continue
    score = np.full(n, -np.inf, np.float64)
    if not fps:
        return score, 0
    A = np.asarray(fps, np.float32)
    sv = np.asarray(weights, np.float64)
    ix = np.where(ok)[0]
    if len(ix):
        inter = E[ix] @ A.T
        sum_e = E.sum(1, dtype=np.float64)[ix]
        sum_a = A.sum(1, dtype=np.float64)
        tan = np.clip(inter.astype(np.float64) /
                      (sum_e[:, None] + sum_a[None, :] - inter + 1e-9), 0.0, 1.0)
        score[ix] = (tan * sv[None, :]).max(1)
    return score, len(fps)


def _rank(score, keys, truth: str):
    order = dedup_order(keys, score)
    return (order.index(truth) + 1) if truth in order else None


def _window_diagnostics(keys, ok, np_raw, halogen, no_oxygen, truth: str):
    finite = np.isfinite(np_raw)
    tidx = [i for i, k in enumerate(keys) if k == truth]
    first = tidx[0] if tidx else None
    return dict(n_rows=len(keys), n_unique=len(set(keys)), n_ok=int(ok.sum()),
                truth_present=bool(tidx), truth_np=(float(np_raw[first]) if first is not None else None),
                truth_halogen=(bool(halogen[first]) if first is not None else None),
                truth_no_oxygen=(bool(no_oxygen[first]) if first is not None else None),
                np_failed=int((ok & ~finite).sum()),
                np_positive_frac=float((np_raw[finite] > 0).mean()) if finite.any() else None,
                tier_halogen_frac=float(halogen[ok].mean()) if ok.any() else None,
                tier_no_oxygen_frac=float(no_oxygen[ok].mean()) if ok.any() else None)


def calibration_job(task):
    t0 = time.time()
    key, mass, analogs = task
    rows, keys, E, ok, np_raw, raw0, hal, noo = _prepare_window(mass)
    analog, n_anchor = _analog_score(E, ok, analogs)
    out = dict(key=key, n_analog=n_anchor)
    out.update(_window_diagnostics(keys, ok, np_raw, hal, noo, key))
    for alpha in ALPHAS:
        score = analog * np.exp(np.clip(alpha * raw0, -50.0, 50.0))
        out["rank_np" + tag(alpha)] = _rank(score, keys, key)
    filters = dict(hard_any=(~hal & ~noo), hard_halogen=~hal, hard_nooxygen=~noo)
    for name, allowed in filters.items():
        out["rank_" + name] = _rank(np.where(allowed, analog, -np.inf), keys, key)
    out["secs"] = round(time.time() - t0, 2)
    print("cal", key, out["n_rows"], n_anchor, out["secs"], flush=True)
    return out


def _neighbors_by_key(frame: pd.DataFrame, truth: pd.DataFrame, scenario: str):
    """Re-apply the frozen metric-identity exclusion before any score is computed."""
    truth_smi = dict(zip(truth.key.astype(str), truth.smiles.astype(str)))
    own_metric = {k: metric_identity(s) for k, s in truth_smi.items()}
    own_canon = {k: canonicalize_smiles_to_ik14(s) for k, s in truth_smi.items()}
    grouped = {}
    audit = dict(scenario=scenario, input_rows=int(len(frame)), raw_self=0, own_canonical=0, own_metric=0,
                 output_rows=0)
    for r in frame.itertuples(index=False):
        q = str(r.key)
        smi = str(r.smiles)
        if str(r.libkey) == q:
            audit["raw_self"] += 1
            continue
        ck = canonicalize_smiles_to_ik14(smi)
        if own_canon.get(q) is not None and ck == own_canon[q]:
            audit["own_canonical"] += 1
            continue
        mi = metric_identity(smi)
        if own_metric.get(q) is not None and mi == own_metric[q]:
            audit["own_metric"] += 1
            continue
        grouped.setdefault(q, []).append((smi, float(r.modcos)))
    for values in grouped.values():
        values.sort(key=lambda x: -x[1])
        del values[5:]
    audit["output_rows"] = int(sum(map(len, grouped.values())))
    audit["queries_with_neighbours"] = len(grouped)
    return grouped, audit


def _model_scores(spectra, E, ok):
    torch = ab._W["torch"]
    cfg, model = ab._W["cfg"], ab._W["model"]
    records = []
    for s in spectra[:3]:
        p, n = ab._W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = ab._W["metadata"](s["precursor_mz"], s.get("adduct", ""),
                                  s.get("ionization_mode", ""), s.get("collision_energy"))
        records.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            tensors = [torch.as_tensor(np.array([r[j] for r in batch])) for j in range(4)]
            z, p = model.encode_spectra(tensors[0].float(), tensors[1].long(),
                                        tensors[2].float(), tensors[3].long())
            zs.append(z)
            ps.append(p)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)
        scores = np.full(E.shape[0], -np.inf, np.float64)
        for start in range(0, E.shape[0], 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            value = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            value = value + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = value.cpu().numpy()
    return scores


def _add_bench_arm(out, arm, score, keys, truth, base_order):
    order = dedup_order(keys, score)
    rank = (order.index(truth) + 1) if truth in order else None
    base_set = set(base_order)
    new = [k for k in order if k not in base_set][:5]
    exact = merged_rank(base_order, new, POS, truth)
    slot = POS[new.index(truth)] if truth in new else None
    out["rank_" + arm] = rank
    out["rank_" + arm + "_exact"] = exact
    out["rank_" + arm + "_slot"] = slot
    out["n_new_" + arm] = len(new)


def bench_job(task):
    t0 = time.time()
    key, mass, spectra, warm, cold = task
    rows, keys, E, ok, np_raw, raw0, hal, noo = _prepare_window(mass)
    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=len(keys))
    model = _model_scores(spectra, E, ok)
    full_base = dedup_order(keys, model)
    base_order = full_base[:25]
    out = dict(key=key, rank_model=(full_base.index(key) + 1), rank_model_exact=(base_order.index(key) + 1
               if key in base_order else None), error="")
    out.update(_window_diagnostics(keys, ok, np_raw, hal, noo, key))
    filters = dict(hard_any=(~hal & ~noo), hard_halogen=~hal, hard_nooxygen=~noo)
    for scenario, analogs in (("warm", warm), ("cold", cold)):
        analog, n_anchor = _analog_score(E, ok, analogs)
        out[scenario + "_n_analog"] = n_anchor
        for alpha in ALPHAS:
            score = analog * np.exp(np.clip(alpha * raw0, -50.0, 50.0))
            _add_bench_arm(out, scenario + "_np" + tag(alpha), score, keys, key, base_order)
        for name, allowed in filters.items():
            _add_bench_arm(out, scenario + "_" + name, np.where(allowed, analog, -np.inf),
                           keys, key, base_order)
    out["secs"] = round(time.time() - t0, 2)
    print("bench", key, out["n_rows"], out["warm_n_analog"], out["cold_n_analog"], out["secs"], flush=True)
    return out


def calibrate(workers: int) -> None:
    cal = pd.read_parquet(OUT / "calibration_population.parquet")
    nb = pd.read_parquet(OUT / "calibration_neighbors.parquet")
    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))
    tasks = [(str(r.key), float(r.mass), ana.get(str(r.key), [])) for r in cal.itertuples(index=False)]
    print("calibration tasks", len(tasks), "with neighbours", sum(bool(t[2]) for t in tasks), flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(workers, initializer=_init_scorer, initargs=(False,)) as pool:
        rows = pool.map(calibration_job, tasks, chunksize=1)
    curve = {}
    for alpha in ALPHAS:
        ranks = np.asarray([r.get("rank_np" + tag(alpha)) for r in rows], dtype=object)
        vals = np.asarray([rr25(r) for r in ranks], np.float64)
        numeric = pd.to_numeric(pd.Series(ranks), errors="coerce")
        curve[tag(alpha)] = dict(alpha=alpha, mrr25=float(vals.mean()),
                                 top25=float((numeric <= 25).mean()),
                                 top5=float((numeric <= 5).mean()),
                                 median_rank=(float(numeric.median()) if numeric.notna().any() else None))
    # Pre-registered tie rule: least intervention (smallest alpha).
    best = max(curve.values(), key=lambda d: (d["mrr25"], -d["alpha"]))
    payload = dict(n_tasks=len(rows), workers=workers, wall_secs=time.time() - t0,
                   selected_alpha=best["alpha"], selection_metric="calibration pure-analog MRR@25",
                   tie_rule="smallest alpha", curve=curve, rows=rows)
    write_json("calibration.json", payload)
    print("calibration curve", json.dumps(curve, indent=2), "selected", best["alpha"],
          "wall", round(time.time() - t0, 1), flush=True)


def bench(workers: int) -> None:
    pop = _truth_table()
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
    warm, audit_warm = _neighbors_by_key(pd.read_parquet(WORK / "analog_var_neighbors_2ad.parquet"), pop, "warm")
    cold, audit_cold = _neighbors_by_key(pd.read_parquet(WORK / "an_cold_enveda_neighbors.parquet"), pop, "cold")
    tasks = [(str(r.key), float(r.mass), spectra[str(r.key)], warm.get(str(r.key), []), cold.get(str(r.key), []))
             for r in pop.itertuples(index=False)]
    print("bench tasks", len(tasks), "warm/cold neighbours", audit_warm, audit_cold, flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(workers, initializer=_init_scorer, initargs=(True,)) as pool:
        rows = pool.map(bench_job, tasks, chunksize=1)
    errors = [r for r in rows if r.get("error")]
    if errors:
        raise RuntimeError("bench errors: %r" % (errors,))
    payload = dict(n_tasks=len(rows), workers=workers, wall_secs=time.time() - t0,
                   selected_alpha=read_json("calibration.json")["selected_alpha"],
                   neighbour_exclusion_audit=[audit_warm, audit_cold], rows=rows)
    write_json("bench.json", payload)
    print("bench wall", round(time.time() - t0, 1), "saved", OUT / "bench.json", flush=True)


def _metrics(rows, rank_key: str):
    ranks = pd.to_numeric(pd.Series([r.get(rank_key) for r in rows]), errors="coerce")
    vals = np.asarray([rr25(r) for r in ranks], np.float64)
    return dict(n_ranked=int(ranks.notna().sum()), median_rank=(float(ranks.median()) if ranks.notna().any() else None),
                top1=float((ranks == 1).mean()), top5=float((ranks <= 5).mean()),
                top25=float((ranks <= 25).mean()), mrr25=float(vals.mean()),
                legacy_mrr5=float(np.mean([legacy_mrr5(r) for r in ranks])))


def _paired(rows, arm: str, base: str, kind: str, n_boot=4000, seed=7):
    def value(row, prefix):
        if kind == "exact_mrr25":
            return rr25(row.get("rank_" + prefix + "_exact"))
        if kind == "pure_mrr25":
            return rr25(row.get("rank_" + prefix))
        if kind == "exact_legacy_mrr5":
            return legacy_mrr5(row.get("rank_" + prefix + "_exact"))
        if kind == "slot_rr":
            return rr25(row.get("rank_" + prefix + "_slot"))
        raise KeyError(kind)

    a = np.asarray([value(r, arm) for r in rows], np.float64)
    b = np.asarray([value(r, base) for r in rows], np.float64)
    delta = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), (n_boot, len(rows)))
    boot = delta[idx].mean(1)
    return dict(mean=float(delta.mean()), lo95=float(np.quantile(boot, 0.025)),
                hi95=float(np.quantile(boot, 0.975)), p_le0=float((boot <= 0).mean()),
                improved=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                unchanged=int((delta == 0).sum()))


def summarize() -> None:
    calibration = read_json("calibration.json")
    bench_data = read_json("bench.json")
    rows = bench_data["rows"]
    selected = float(calibration["selected_alpha"])
    eval_alphas = sorted({1.0, selected})
    result = dict(n_tasks=len(rows), selected_alpha=selected, alphas=list(ALPHAS),
                  calibration_curve=calibration["curve"],
                  neighbour_exclusion_audit=bench_data["neighbour_exclusion_audit"],
                  bootstrap=dict(draws=4000, seed=7, unit="query, paired"), scenarios={})
    cal_rows = calibration["rows"]
    cal_base = "np0"
    result["calibration_arms"] = {}
    for arm in ["np" + tag(a) for a in eval_alphas] + ["hard_any", "hard_halogen", "hard_nooxygen"]:
        result["calibration_arms"][arm] = dict(
            pure=_metrics(cal_rows, "rank_" + arm),
            delta_pure_mrr25=_paired(cal_rows, arm, cal_base, "pure_mrr25"))
    result["calibration_diagnostics"] = dict(
        truth_np_quantiles=pd.Series([r["truth_np"] for r in cal_rows], dtype=float).quantile(
            [0, .1, .25, .5, .75, .9, 1]).to_dict(),
        truth_np_positive_frac=float(np.mean([float(r["truth_np"]) > 0 for r in cal_rows])),
        truth_halogen=int(sum(bool(r["truth_halogen"]) for r in cal_rows)),
        truth_no_oxygen=int(sum(bool(r["truth_no_oxygen"]) for r in cal_rows)),
        truth_hard_any_dropped=int(sum(bool(r["truth_halogen"] or r["truth_no_oxygen"]) for r in cal_rows)),
        tier_np_positive_frac_mean=float(np.mean([r["np_positive_frac"] for r in cal_rows])),
        np_failed=int(sum(r["np_failed"] for r in cal_rows)),
        queries_with_neighbours=int(sum(r["n_analog"] > 0 for r in cal_rows)))
    for scenario in ("warm", "cold"): 
        base = scenario + "_np0"
        arms = [scenario + "_np" + tag(a) for a in eval_alphas]
        arms += [scenario + "_hard_any", scenario + "_hard_halogen", scenario + "_hard_nooxygen"]
        block = dict(baseline=dict(
            pure=_metrics(rows, "rank_" + base), exact=_metrics(rows, "rank_" + base + "_exact"),
            slot=_metrics(rows, "rank_" + base + "_slot")), arms={})
        for arm in arms:
            block["arms"][arm] = dict(
                pure=_metrics(rows, "rank_" + arm), exact=_metrics(rows, "rank_" + arm + "_exact"),
                slot=_metrics(rows, "rank_" + arm + "_slot"),
                delta_exact_mrr25=_paired(rows, arm, base, "exact_mrr25"),
                delta_pure_mrr25=_paired(rows, arm, base, "pure_mrr25"),
                delta_exact_legacy_mrr5=_paired(rows, arm, base, "exact_legacy_mrr5"),
                delta_slot_rr=_paired(rows, arm, base, "slot_rr"))
        block["model"] = dict(full=_metrics(rows, "rank_model"), exact=_metrics(rows, "rank_model_exact"))
        block["diagnostics"] = dict(
            truth_np_quantiles=pd.Series([r["truth_np"] for r in rows], dtype=float).quantile(
                [0, .1, .25, .5, .75, .9, 1]).to_dict(),
            truth_np_positive_frac=float(np.mean([float(r["truth_np"]) > 0 for r in rows])),
            truth_halogen=int(sum(bool(r["truth_halogen"]) for r in rows)),
            truth_no_oxygen=int(sum(bool(r["truth_no_oxygen"]) for r in rows)),
            truth_hard_any_dropped=int(sum(bool(r["truth_halogen"] or r["truth_no_oxygen"]) for r in rows)),
            tier_np_positive_frac_mean=float(np.mean([r["np_positive_frac"] for r in rows])),
            tier_halogen_frac_mean=float(np.mean([r["tier_halogen_frac"] for r in rows])),
            tier_no_oxygen_frac_mean=float(np.mean([r["tier_no_oxygen_frac"] for r in rows])),
            np_failed=int(sum(r["np_failed"] for r in rows)),
            queries_with_neighbours=int(sum(r[scenario + "_n_analog"] > 0 for r in rows)))
        result["scenarios"][scenario] = block

    warm_base = result["scenarios"]["warm"]["baseline"]
    result["baseline_reconciliation"] = dict(
        expected_warm_pure_legacy_mrr5=0.21841666666666668,
        observed_warm_pure_legacy_mrr5=warm_base["pure"]["legacy_mrr5"],
        expected_warm_exact_legacy_mrr5=0.10666666666666666,
        observed_warm_exact_legacy_mrr5=warm_base["exact"]["legacy_mrr5"],
        expected_model_mrr25=0.030157185206098253,
        observed_model_mrr25=result["scenarios"]["warm"]["model"]["full"]["mrr25"])
    checks = result["baseline_reconciliation"]
    assert abs(checks["expected_warm_pure_legacy_mrr5"] - checks["observed_warm_pure_legacy_mrr5"]) < 1e-10
    assert abs(checks["expected_warm_exact_legacy_mrr5"] - checks["observed_warm_exact_legacy_mrr5"]) < 1e-10
    assert abs(checks["expected_model_mrr25"] - checks["observed_model_mrr25"]) < 1e-10
    result["runtime_secs"] = dict(prepare=read_json("prepare.json")["wall_secs"],
                                  calibration=calibration["wall_secs"], bench=bench_data["wall_secs"])
    write_json("results.json", result)

    print("selected alpha", selected)
    print("calibration", json.dumps(calibration["curve"], indent=2))
    for scenario, block in result["scenarios"].items():
        print("\n", scenario.upper(), "baseline", json.dumps(block["baseline"], indent=2))
        print("diagnostics", json.dumps(block["diagnostics"], indent=2, default=str))
        for name, arm in block["arms"].items():
            d = arm["delta_exact_mrr25"]
            print(name, "pure med", arm["pure"]["median_rank"], "pure mrr25", round(arm["pure"]["mrr25"], 6),
                  "exact mrr25", round(arm["exact"]["mrr25"], 6),
                  "delta", round(d["mean"], 6), "CI", [round(d["lo95"], 6), round(d["hi95"], 6)],
                  "pure delta", round(arm["delta_pure_mrr25"]["mean"], 6))
    print("baseline reconciliation", json.dumps(result["baseline_reconciliation"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--n-cal", type=int, default=160)
    p.add_argument("--seed", type=int, default=17)
    for name in ("calibrate", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=6)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.command == "prepare":
        prepare(args.n_cal, args.seed)
    elif args.command == "calibrate":
        calibrate(args.workers)
    elif args.command == "bench":
        bench(args.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
