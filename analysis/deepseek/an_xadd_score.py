"""Score pre-registered AN_XADD anchors through the exact shipped five-slot merge.

Primary metric: MRR@25 of the exact 25-candidate list, paired against the native-anchor shipped
baseline (not against the model-only list).  All scenarios share one neural/tier computation per query.
A query with no anchors is a no-op, so its baseline and augmented ranks both equal the model-list rank.

Run after retrieval:
  py -3.14 -X utf8 analysis/deepseek/an_xadd_score.py --scenarios warm cold colder --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab
from analog_variants import dedup_order, merged_rank

WORK = ab.WORK
POS = (2, 4, 6, 8, 10)
ARMS = ("native", "all", "orphan")


def rr25(rank):
    return 0.0 if rank is None or not np.isfinite(rank) or rank > 25 else 1.0 / max(float(rank), 1.0)


def mrr5_value(rank):
    return 0.0 if rank is None or not np.isfinite(rank) or rank > 5 else 1.0 / (2.0 * max(float(rank), 1.0))


def job(task):
    t0 = time.time()
    key, mass, spectra, anchor_sets = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    keys = [ab._W["ik"][lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows)
    tidx = keys.index(key)

    cfg = ab._W["cfg"]
    model = ab._W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = ab._W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = ab._W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
                                 s.get("collision_energy"))
        p_records.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(p_records), 64):
            b = p_records[start:start + 64]
            t = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            z, p = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(z); ps.append(p)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)

    E = np.zeros((n_rows, cfg["fp_bits"]), np.float32)
    ok = np.zeros(n_rows, bool)
    for i, smi in enumerate(smis):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = s.cpu().numpy()
    base_order = dedup_order(keys, scores, top=25)
    base_set = set(base_order)
    rank_model = base_order.index(key) + 1 if key in base_order else None
    out = dict(key=key, n_rows=n_rows, rank_model=rank_model, rr25_model=rr25(rank_model))
    ix_ok = np.where(ok)[0]
    sumE = E.sum(1, dtype=np.float64)

    for scenario, arms in anchor_sets.items():
        for arm in ARMS:
            analogs = arms.get(arm, [])
            prefix = scenario + "__" + arm
            out[prefix + "__n_analog"] = len(analogs)
            if not analogs:
                out[prefix + "__rank_exact"] = rank_model
                out[prefix + "__rr25"] = rr25(rank_model)
                out[prefix + "__mrr5"] = mrr5_value(rank_model)
                out[prefix + "__rank_analog"] = None
                out[prefix + "__rr25_analog"] = 0.0
                out[prefix + "__truth_vote"] = 0.0
                out[prefix + "__truth_tmax"] = 0.0
                out[prefix + "__truth_new_rank"] = None
                continue
            A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
            weights = np.zeros(len(analogs), np.float64)
            valid = np.zeros(len(analogs), bool)
            for j, rec in enumerate(analogs):
                mol = Chem.MolFromSmiles(rec["smiles"])
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                A[j] = gen.GetFingerprintAsNumPy(mol)
                weights[j] = max(0.0, float(rec["modcos"])) ** 4
                valid[j] = True
            A, weights = A[valid], weights[valid]
            valid_analogs = [r for r, keep in zip(analogs, valid) if keep]
            if not len(A):
                out[prefix + "__rank_exact"] = rank_model
                out[prefix + "__rr25"] = rr25(rank_model)
                out[prefix + "__mrr5"] = mrr5_value(rank_model)
                out[prefix + "__rank_analog"] = None
                out[prefix + "__rr25_analog"] = 0.0
                out[prefix + "__truth_vote"] = 0.0
                out[prefix + "__truth_tmax"] = 0.0
                out[prefix + "__truth_new_rank"] = None
                continue
            sumA = A.sum(1, dtype=np.float64)
            inter = E[ix_ok] @ A.T
            T = np.clip(inter.astype(np.float64) /
                        (sumE[ix_ok, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
            amax = np.full(n_rows, -np.inf, np.float64)
            amax[ix_ok] = (T * weights[None, :]).max(1)
            cand = dedup_order(keys, amax)
            new = [c for c in cand if c not in base_set][:5]
            rank_exact = merged_rank(base_order, new, POS, key)
            rank_analog = cand.index(key) + 1 if key in cand else None
            truth_local = T[list(ix_ok).index(tidx)] if ok[tidx] else np.zeros(len(A))
            truth_products = truth_local * weights
            best_j = int(np.argmax(truth_products)) if len(truth_products) else -1
            out[prefix + "__rank_exact"] = rank_exact
            out[prefix + "__rr25"] = rr25(rank_exact)
            out[prefix + "__mrr5"] = mrr5_value(rank_exact)
            out[prefix + "__rank_analog"] = rank_analog
            out[prefix + "__rr25_analog"] = rr25(rank_analog)
            out[prefix + "__truth_vote"] = float(truth_products.max()) if len(truth_products) else 0.0
            out[prefix + "__truth_tmax"] = float(truth_local.max()) if len(truth_local) else 0.0
            out[prefix + "__truth_new_rank"] = new.index(key) + 1 if key in new else None
            if best_j >= 0:
                best = valid_analogs[best_j]
                out[prefix + "__truth_best_libkey"] = best["libkey"]
                out[prefix + "__truth_best_pair"] = best["qadd"] + ">" + best["ladd"]
                out[prefix + "__truth_best_modcos"] = float(best["modcos"])
            out[prefix + "__new_keys"] = new
    out["secs"] = round(time.time() - t0, 1)
    print("done", key, n_rows, out["secs"], flush=True)
    return out


def bootstrap(rows, scenarios, draws=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    n = len(rows)
    indices = rng.integers(0, n, (draws, n))
    result = {}
    for scenario in scenarios:
        native = np.array([r[f"{scenario}__native__rr25"] for r in rows], float)
        model = np.array([r["rr25_model"] for r in rows], float)
        result[scenario] = {
            "model_mrr25": float(model.mean()), "native_mrr25": float(native.mean()),
            "native_delta_vs_model": float(native.mean() - model.mean()),
        }
        for arm in ARMS:
            values = np.array([r[f"{scenario}__{arm}__rr25"] for r in rows], float)
            m5 = np.array([r[f"{scenario}__{arm}__mrr5"] for r in rows], float)
            delta = values - native
            samples = delta[indices].mean(1)
            analog_values = np.array([r[f"{scenario}__{arm}__rr25_analog"] for r in rows], float)
            analog_native = np.array([r[f"{scenario}__native__rr25_analog"] for r in rows], float)
            analog_delta = analog_values - analog_native
            analog_samples = analog_delta[indices].mean(1)
            native_vote = np.array([r[f"{scenario}__native__truth_vote"] for r in rows], float)
            vote = np.array([r[f"{scenario}__{arm}__truth_vote"] for r in rows], float)
            result[scenario][arm] = {
                "mrr25": float(values.mean()), "delta_vs_native": float(delta.mean()),
                "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
                "p_le0": float((samples <= 0).mean()),
                "analog_mrr25": float(analog_values.mean()),
                "analog_delta_vs_native": float(analog_delta.mean()),
                "analog_ci95": [float(np.quantile(analog_samples, 0.025)),
                                float(np.quantile(analog_samples, 0.975))],
                "gained_queries": int((delta > 1e-12).sum()), "harmed_queries": int((delta < -1e-12).sum()),
                "changed_queries": int((np.abs(delta) > 1e-12).sum()),
                "sum_delta_rr": float(delta.sum()),
                "entered_top25": int(sum((r[f"{scenario}__native__rank_exact"] is None or
                                           r[f"{scenario}__native__rank_exact"] > 25) and
                                          r[f"{scenario}__{arm}__rank_exact"] is not None and
                                          r[f"{scenario}__{arm}__rank_exact"] <= 25 for r in rows)),
                "left_top25": int(sum(r[f"{scenario}__native__rank_exact"] is not None and
                                       r[f"{scenario}__native__rank_exact"] <= 25 and
                                       (r[f"{scenario}__{arm}__rank_exact"] is None or
                                        r[f"{scenario}__{arm}__rank_exact"] > 25) for r in rows)),
                "truth_new_insertions": int(sum(r[f"{scenario}__{arm}__truth_new_rank"] is not None for r in rows)),
                "extra_truth_new_insertions": int(sum(r[f"{scenario}__{arm}__truth_new_rank"] is not None and
                                                       r[f"{scenario}__native__truth_new_rank"] is None for r in rows)),
                "truth_vote_increase_queries": int((vote > native_vote + 1e-12).sum()),
                "truth_vote_decrease_queries": int((vote < native_vote - 1e-12).sum()),
                "truth_vote_sum_delta": float((vote - native_vote).sum()),
                "mrr5_exact": float(m5.mean()),
            }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["warm", "cold", "colder"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    scenarios = list(a.scenarios)
    anchor_sets = {}
    for scenario in scenarios:
        path = WORK / ("an_xadd_anchors_%s.parquet" % scenario)
        frame = pd.read_parquet(path)
        by = {}
        for (key, arm), group in frame.groupby(["key", "arm"], sort=False):
            group = group.sort_values("prank")
            by.setdefault(str(key), {})[arm] = group[["smiles", "modcos", "libkey", "qadd", "ladd"]].to_dict("records")
        anchor_sets[scenario] = by
        print("loaded", scenario, len(frame), "anchors", len(by), "queries", flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[cols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    spectra_by = {}
    for r in sp.itertuples(index=False):
        spectra_by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    tasks = []
    for r in pop.itertuples(index=False):
        key = str(r.key)
        sets = {scenario: {arm: anchor_sets[scenario].get(key, {}).get(arm, []) for arm in ARMS}
                for scenario in scenarios}
        tasks.append((key, float(r.mass), spectra_by[key], sets))

    t0 = time.time()
    from multiprocessing import Pool
    with Pool(a.workers, initializer=ab._init) as pool:
        rows = pool.map(job, tasks, chunksize=1)
    print("score wall", round(time.time() - t0, 1), flush=True)
    errors = [r for r in rows if "error" in r]
    if errors:
        raise RuntimeError("scoring errors: %r" % errors)
    summary = bootstrap(rows, scenarios, draws=a.draws)
    out = dict(scenarios=scenarios, arms=ARMS, metric="MRR@25 exact shipped 25-list; paired vs native",
               positions=POS, anchor_weight="max(0, modified_cosine)**4", draws=a.draws, seed=20261203,
               wall_s=time.time() - t0, summary=summary, rows=rows)
    path = WORK / "an_xadd_scores.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_pickle(WORK / "an_xadd_score_rows.pkl")
    print(json.dumps(summary, indent=2), flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
