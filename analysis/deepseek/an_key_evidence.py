"""AN-KEY question 2: max vs sum vs log-sum-exp over pre-dedup fused variants.

The score arrays are not saved by the old benches. This reruns an_full_bench.job's exact
full-window model+analogue path, adding only f47 official-identity grouping, leak guards,
and the preregistered arms. Both warm and cold neighbours are evaluated per model pass.

Example:
  py -3.14 -B -X utf8 analysis/deepseek/an_key_evidence.py --workers 6 --out an_key_evidence.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import rdkit

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
import analog_bench as ab  # noqa: E402
import an_full_bench as af  # noqa: E402
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

POWERS = (1, 4)
ARMS = ("max", "sum", "lse")


@lru_cache(maxsize=10000)
def official(smi: str):
    return canonicalize_smiles_to_ik14(smi)


def init_worker():
    ab._init()


def aggregate(groups: dict, method: str) -> dict:
    out = {}
    for key, by_smiles in groups.items():
        # Exact duplicate strings are one variant. Their model scores should be equal;
        # max makes that cleaning deterministic even if a malformed input disagrees.
        vals = list(by_smiles.values())
        if method == "max":
            out[key] = max(vals)
        elif method == "sum":
            out[key] = float(np.sum(vals, dtype=np.float64))
        elif method == "lse":
            m = max(vals)
            out[key] = float(m + np.log(np.exp(np.asarray(vals) - m).sum()))
        else:
            raise ValueError(method)
    return out


def order_scores(scores: dict) -> list:
    return sorted(scores, key=lambda k: (-scores[k], k))


def truth_rank(order: list, truth: str) -> int:
    return order.index(truth) + 1 if truth in order else 0


def build_groups(metric_keys, smis, fused, deduplicate_strings=True):
    groups = {}
    for off, smi, value in zip(metric_keys, smis, fused):
        value = float(value)
        if off is None or not np.isfinite(value):
            continue
        bucket = groups.setdefault(off, {})
        if deduplicate_strings:
            if smi not in bucket or value > bucket[smi]:
                bucket[smi] = value
        else:
            # A unique surrogate preserves raw duplicate rows for the sensitivity cut.
            bucket[f"{smi}\x00{len(bucket)}"] = value
    return groups


def job(task):
    t0 = time.time()
    key, mass, spectra, neighbour_sets = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    base_out = dict(key=key, n_rows=n_rows, error="", scenarios={})
    if not n_rows:
        base_out["error"] = "empty window"
        return base_out
    keys = [ab._W["ik"][lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    if key not in keys:
        base_out["error"] = "truth absent"
        return base_out

    cfg, model = ab._W["cfg"], ab._W["model"]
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
            tensors = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            zq_, pq_ = model.encode_spectra(tensors[0].float(), tensors[1].long(),
                                            tensors[2].float(), tensors[3].long())
            zs.append(zq_)
            ps.append(pq_)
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
            value = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            value = value + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = value.cpu().numpy()

    # Official identities are computed on the same pre-dedup rows, never reconstructed
    # from the raw-key representatives after information has been discarded.
    metric_keys = [official(smi) for smi in smis]
    truth_offsets = {metric_keys[i] for i, raw in enumerate(keys)
                     if raw == key and metric_keys[i] is not None}
    if len(truth_offsets) != 1:
        base_out["error"] = f"truth official identity count={len(truth_offsets)}"
        base_out["truth_official_candidates"] = sorted(truth_offsets)
        return base_out
    truth_off = next(iter(truth_offsets))
    base_out["truth_official"] = truth_off
    raw_to_off = {}
    raw_conflicts = 0
    for raw, off in zip(keys, metric_keys):
        if off is None:
            continue
        if raw in raw_to_off and raw_to_off[raw] != off:
            raw_conflicts += 1
        raw_to_off.setdefault(raw, off)
    base_out["raw_to_official_conflicts"] = raw_conflicts

    for scenario, original_analogs in neighbour_sets.items():
        sout = dict(n_input_analogs=len(original_analogs), n_drop_raw_self=0,
                    n_drop_metric_self=0, powers={})
        analogs = []
        for smi, modcos, libkey in original_analogs:
            if str(libkey) == key:
                sout["n_drop_raw_self"] += 1
                continue
            off = official(smi)
            if off is not None and off == truth_off:
                sout["n_drop_metric_self"] += 1
                continue
            analogs.append((smi, modcos))
        sout["n_retained_analogs"] = len(analogs)

        A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
        raw_w = np.zeros(len(analogs), np.float64)
        aok = np.zeros(len(analogs), bool)
        for j, (smi, modcos) in enumerate(analogs):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            A[j] = gen.GetFingerprintAsNumPy(mol)
            raw_w[j] = max(0.0, float(modcos))
            aok[j] = True
        A, raw_w = A[aok], raw_w[aok]
        sout["n_valid_analogs"] = len(A)
        if not len(A):
            base_out["scenarios"][scenario] = sout
            continue

        sum_e = E.sum(1, dtype=np.float64)
        sum_a = A.sum(1, dtype=np.float64)
        ix = np.where(ok)[0]
        inter = E[ix] @ A.T
        tan = np.clip(inter.astype(np.float64) /
                      (sum_e[ix, None] + sum_a[None, :] - inter + 1e-9), 0.0, 1.0)
        finite = np.isfinite(scores)
        zm = af.z(scores, finite)
        for power in POWERS:
            sv = raw_w ** power
            cols = np.argsort(-sv, kind="stable")[:5]
            amax = np.full(n_rows, -np.inf, np.float64)
            amax[ix] = (tan[:, cols] * sv[None, cols]).max(1)
            za = af.z(amax, ok)
            fused = np.where(finite, zm + za, -np.inf)

            raw_order = af.dedup_order(keys, fused)
            raw_rank_existing = truth_rank(raw_order, key)
            raw_off_order = [raw_to_off.get(raw) for raw in raw_order]
            raw_rank_official = next((i + 1 for i, off in enumerate(raw_off_order)
                                      if off is not None and off == truth_off), 0)
            groups = build_groups(metric_keys, smis, fused, deduplicate_strings=True)
            scores_by_arm = {arm: aggregate(groups, arm) for arm in ARMS}
            orders = {arm: order_scores(scores_by_arm[arm]) for arm in ARMS}
            ranks = {arm: truth_rank(orders[arm], truth_off) for arm in ARMS}
            pout = dict(
                eligible=True, rank_raw_existing=raw_rank_existing,
                rank_raw_official=raw_rank_official,
                top1_raw_official=(raw_off_order[0] if raw_off_order else None),
                ranks=ranks, top1={arm: (orders[arm][0] if orders[arm] else None) for arm in ARMS},
                n_scored_rows=int(np.isfinite(fused).sum()),
                n_distinct_scored_smiles=len({smi for smi, value in zip(smis, fused)
                                              if np.isfinite(value)}),
                n_raw_keys=len({raw for raw, value in zip(keys, fused)
                                if np.isfinite(value)}),
                n_official_identities=len(groups),
                n_exact_duplicate_rows=int(np.isfinite(fused).sum()) - len(
                    {smi for smi, value in zip(smis, fused) if np.isfinite(value)}),
                group_size_histogram=dict(Counter(str(len(bucket)) for bucket in groups.values())),
                truth_official=truth_off,
                truth_group_size=len(groups.get(truth_off, {})),
                truth_variant_scores=sorted(groups.get(truth_off, {}).values(), reverse=True),
                top_group_sizes={arm: len(groups.get(orders[arm][0], {})) if orders[arm] else 0
                                 for arm in ARMS},
                top_scores={arm: scores_by_arm[arm][orders[arm][0]] if orders[arm] else None
                            for arm in ARMS},
            )
            pout["n_multi_groups"] = sum(len(bucket) > 1 for bucket in groups.values())
            pout["max_group_size"] = max((len(bucket) for bucket in groups.values()), default=0)
            pout["n_excess_variants"] = pout["n_distinct_scored_smiles"] - len(groups)
            if pout["n_exact_duplicate_rows"]:
                raw_groups = build_groups(metric_keys, smis, fused, deduplicate_strings=False)
                pout["raw_row_sensitivity"] = {
                    arm: truth_rank(order_scores(aggregate(raw_groups, arm)), truth_off)
                    for arm in ("sum", "lse")}
            sout["powers"][str(power)] = pout
        base_out["scenarios"][scenario] = sout
    base_out["secs"] = time.time() - t0
    print("done", key, n_rows, round(base_out["secs"], 1), flush=True)
    return base_out


def rr(rank):
    return 1.0 / rank if 1 <= rank <= 25 else 0.0


def summarise(rows, n_boot=20000, seed=20261205):
    rng = np.random.default_rng(seed)
    summaries = {}
    for scenario in ("warm", "cold"):
        for power in POWERS:
            selected = []
            untreated = 0
            for row in rows:
                if row.get("error"):
                    continue
                p = row["scenarios"].get(scenario, {}).get("powers", {}).get(str(power))
                if p and p.get("eligible"):
                    selected.append((row["key"], p))
                else:
                    untreated += 1
            if not selected:
                continue
            n = len(selected)
            idx = rng.integers(0, n, (n_boot, n))
            base_rr = np.array([rr(p["ranks"]["max"]) for _, p in selected])
            raw_rr = np.array([rr(p["rank_raw_official"]) for _, p in selected])
            existing_rr = np.array([rr(p["rank_raw_existing"]) for _, p in selected])
            result = dict(n=n, untreated=untreated,
                          raw_existing_raw_truth_mrr25=float(existing_rr.mean()),
                          raw_order_official_truth_mrr25=float(raw_rr.mean()),
                          max_mrr25=float(base_rr.mean()),
                          max_top1=float(np.mean([p["ranks"]["max"] == 1 for _, p in selected])),
                          arms={})
            # Identity-dedup-only control: same max evidence, raw order vs official groups.
            delta = base_rr - raw_rr
            result["max_vs_raw_order_official"] = dict(
                delta_mrr25=float(delta.mean()),
                lo95=float(np.quantile(delta[idx].mean(1), 0.025)),
                hi95=float(np.quantile(delta[idx].mean(1), 0.975)))
            for arm in ("sum", "lse"):
                arm_rr = np.array([rr(p["ranks"][arm]) for _, p in selected])
                d = arm_rr - base_rr
                wins = losses = ties = 0
                top_wins = top_losses = top_other = top_changes = 0
                transition_examples = []
                for (mid, p), a, b in zip(selected, arm_rr, base_rr):
                    if a > b:
                        wins += 1
                    elif a < b:
                        losses += 1
                    else:
                        ties += 1
                    old_top = p["top1"]["max"]
                    new_top = p["top1"][arm]
                    changed = old_top != new_top
                    top_changes += changed
                    old_correct = p["ranks"]["max"] == 1
                    new_correct = p["ranks"][arm] == 1
                    kind = None
                    if not old_correct and new_correct:
                        top_wins += 1
                        kind = "win"
                    elif old_correct and not new_correct:
                        top_losses += 1
                        kind = "loss"
                    elif changed:
                        top_other += 1
                        kind = "other"
                    if changed and len(transition_examples) < 50:
                        transition_examples.append(dict(
                            mid=mid, kind=kind, old_rank=p["ranks"]["max"], new_rank=p["ranks"][arm],
                            old_top=old_top, new_top=new_top, truth=p["truth_official"],
                            truth_group_size=p["truth_group_size"],
                            old_top_group_size=p["top_group_sizes"]["max"],
                            new_top_group_size=p["top_group_sizes"][arm],
                            old_top_score=p["top_scores"]["max"], new_top_score=p["top_scores"][arm]))
                result["arms"][arm] = dict(
                    mrr25=float(arm_rr.mean()), top1=float(np.mean(arm_rr == 1.0)),
                    delta_mrr25=float(d.mean()),
                    lo95=float(np.quantile(d[idx].mean(1), 0.025)),
                    hi95=float(np.quantile(d[idx].mean(1), 0.975)),
                    p_le0=float(np.mean(d[idx].mean(1) <= 0)),
                    rank_wins=wins, rank_losses=losses, rank_ties=ties,
                    top1_changes=top_changes, top1_wins=top_wins,
                    top1_losses=top_losses, top1_other_changes=top_other,
                    transition_examples=transition_examples)
            for name, fn in (("n_scored_rows", np.sum), ("n_distinct_scored_smiles", np.sum),
                             ("n_raw_keys", np.sum), ("n_official_identities", np.sum),
                             ("n_exact_duplicate_rows", np.sum), ("n_multi_groups", np.sum),
                             ("n_excess_variants", np.sum), ("max_group_size", np.max)):
                result[name] = int(fn([p[name] for _, p in selected]))
            result["molecules_with_multi_groups"] = int(sum(p["n_multi_groups"] > 0 for _, p in selected))
            result["truth_in_multi_group"] = int(sum(p["truth_group_size"] > 1 for _, p in selected))
            summaries[f"{scenario}_pow{power}"] = result
    return summaries


def reconcile(rows):
    out = {}
    files = dict(warm=W / "an_full_warm.json", cold=W / "an_full_cold.json")
    for scenario, path in files.items():
        if not path.exists():
            out[scenario] = dict(status="prior output unavailable", path=str(path))
            continue
        prior = json.loads(path.read_text(encoding="utf-8"))
        old = {str(r["key"]): r for r in prior["rows"]}
        for power in POWERS:
            arm = f"rep_full{power}"
            compared = mismatches = missing_prior = 0
            examples = []
            for row in rows:
                p = row["scenarios"].get(scenario, {}).get("powers", {}).get(str(power))
                if not p or row["key"] not in old:
                    continue
                previous = old[row["key"]].get(arm)
                if previous is None or (isinstance(previous, float) and np.isnan(previous)):
                    missing_prior += 1
                    continue
                compared += 1
                new = p["rank_raw_existing"] or None
                if new != previous:
                    mismatches += 1
                    if len(examples) < 20:
                        examples.append(dict(mid=row["key"], old=previous, new=new))
            out[f"{scenario}_pow{power}"] = dict(
                prior_file=str(path.relative_to(ROOT)), arm=arm, compared=compared,
                missing_prior=missing_prior, mismatches=mismatches, examples=examples)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="an_key_evidence.json")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--max-tasks-per-child", type=int, default=3)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if not args.out.endswith(".json") or Path(args.out).name != args.out:
        raise ValueError("--out must be a JSON filename under analysis/deepseek/work")
    t0 = time.time()
    pop = pd.read_parquet(W / "big_depth_population.parquet")
    sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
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

    neighbour_sets = {}
    for scenario, filename in (("warm", "analog_var_neighbors_2ad.parquet"),
                               ("cold", "an_cold_enveda_neighbors.parquet")):
        frame = pd.read_parquet(W / filename)
        grouped = {}
        for r in frame.itertuples(index=False):
            grouped.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos), str(r.libkey)))
        neighbour_sets[scenario] = grouped

    tasks = []
    for r in pop.itertuples(index=False):
        key = str(r.key)
        if key not in spectra_by:
            continue
        tasks.append((key, float(r.mass), spectra_by[key],
                      {scenario: groups.get(key, []) for scenario, groups in neighbour_sets.items()}))
    if args.limit:
        tasks = tasks[:args.limit]
    print("tasks", len(tasks), "workers", args.workers, flush=True)
    with Pool(args.workers, initializer=init_worker) as pool:
        rows = pool.map(job, tasks, chunksize=1)

    payload = dict(
        rdkit=rdkit.__version__, wall_secs=time.time() - t0, workers=args.workers,
        definition="f47: stereo strip BEFORE tautomer canonicalisation, then InChIKey14",
        score="an_full_bench full-window z(model)+z(analogue), top five anchors, lambda=1",
        arms=dict(max="max fused score per official identity", sum="literal sum of fused scores",
                  lse="untempered log(sum(exp(fused scores)))"),
        duplicate_policy="one row per exact SMILES within identity; distinct stereo/tautomer strings retained",
        sources=dict(an_full="analysis/deepseek/an_full_bench.py",
                     analog_bench="analysis/deepseek/analog_bench.py",
                     f47="analysis/formulainj/_frozen/cells/f47.py"),
        source_sha256={name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                       for name, path in dict(an_full="analysis/deepseek/an_full_bench.py",
                                              analog_bench="analysis/deepseek/analog_bench.py",
                                              f47="analysis/formulainj/_frozen/cells/f47.py").items()},
        errors=[dict(key=r["key"], error=r["error"]) for r in rows if r.get("error")],
        leak_drops={scenario: dict(
            raw_self=sum(r["scenarios"].get(scenario, {}).get("n_drop_raw_self", 0) for r in rows),
            metric_self=sum(r["scenarios"].get(scenario, {}).get("n_drop_metric_self", 0) for r in rows),
            input=sum(r["scenarios"].get(scenario, {}).get("n_input_analogs", 0) for r in rows),
            retained=sum(r["scenarios"].get(scenario, {}).get("n_retained_analogs", 0) for r in rows))
            for scenario in ("warm", "cold")},
        reconciliation=reconcile(rows), summary=summarise(rows, n_boot=args.boot), rows=rows)
    dest = W / args.out
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nreconciliation", json.dumps(payload["reconciliation"], indent=1))
    print("leak drops", json.dumps(payload["leak_drops"], indent=1))
    for name, s in payload["summary"].items():
        print("\n", name, "n", s["n"], "untreated", s["untreated"],
              "multi", s["molecules_with_multi_groups"], "exact duplicates", s["n_exact_duplicate_rows"])
        print(" max MRR", round(s["max_mrr25"], 6), "raw official MRR", round(s["raw_order_official_truth_mrr25"], 6))
        for arm in ("sum", "lse"):
            a = s["arms"][arm]
            print(" ", arm, "dMRR", round(a["delta_mrr25"], 6),
                  "CI", [round(a["lo95"], 6), round(a["hi95"], 6)],
                  "rank W/L/T", [a["rank_wins"], a["rank_losses"], a["rank_ties"]],
                  "top1 changes/W/L/other", [a["top1_changes"], a["top1_wins"], a["top1_losses"],
                                               a["top1_other_changes"]])
    print("\nsaved", dest, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
