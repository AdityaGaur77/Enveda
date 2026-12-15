"""T12_SLOTS: audit and price final-list compaction + fill on the 116 r5-clean lists.

Primary order is the n1_leakfree.md sanpier stand-in. The baseline is the explicit
stable top-25 list; the arm streams the full scored pool in that same order, keeps
only valid, previously unseen official metric identities, and stops at 25. Thus it
only removes invalid/duplicate slots and backfills from deeper ranked candidates.

Random control: san + lambda*z(N(0,1)), explicit top 25 without hygiene, lambda
fit-selected independently on every draw over the md5-fit half; test-half delta is
reported. 300 draws and the slot-task lambda grid are the defaults.

Writes only analysis/deepseek/work/t12_slots_audit.{json,txt}.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
F47 = ROOT / "analysis/formulainj/_frozen/cells/f47.py"
GRID = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
RDLogger.DisableLog("rdApp.*")

spec = importlib.util.spec_from_file_location("t12_official_metric", F47)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def z(v):
    """The n1_leakfree finite-only z convention."""
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


@lru_cache(maxsize=None)
def chem_info(s):
    """Official identity plus raw/planar representations for twin attribution."""
    base = dict(valid=False, identity=None, k14=None, raw14=None, raw_full=None,
                planar=None, stereo=None)
    if not isinstance(s, str) or not s:
        return base
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return base
        ident = official.metric_identity(s)
        if ident is None:
            return base
        raw_full = Chem.MolToInchiKey(m) or None
        stereo = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        Chem.RemoveStereochemistry(m)
        planar = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        return dict(valid=True, identity=ident, k14=ident[0],
                    raw14=raw_full[:14] if raw_full else None, raw_full=raw_full,
                    planar=planar, stereo=stereo)
    except (ValueError, RuntimeError, TypeError):
        return base


def compact_fill(order, infos, limit=25):
    out, seen = [], set()
    for i in order:
        ident = infos[i]["identity"]
        if ident is not None and ident not in seen:
            seen.add(ident)
            out.append(int(i))
            if len(out) == limit:
                break
    return out


def first_rr(indices, truth_mask):
    if not indices:
        return 0.0, 0
    hits = np.flatnonzero(truth_mask[np.asarray(indices, dtype=int)])
    if not len(hits):
        return 0.0, 0
    rank = int(hits[0]) + 1
    return (1.0 / rank if rank <= 25 else 0.0), rank


def summarize_groups(group_rows):
    """Pair-level diagnosis; pair classes need not sum to duplicate excess."""
    pairs = Counter()
    group_flags = Counter()
    for members in group_rows:
        flags = set()
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                sa, sb = members[a]["smiles"], members[b]["smiles"]
                if sa == sb:
                    cls = "exact_string"
                else:
                    ia, ib = members[a]["info"], members[b]["info"]
                    if ia["planar"] != ib["planar"]:
                        cls = "different_planar__tautomer_or_other"
                    elif ia["stereo"] != ib["stereo"]:
                        cls = "stereo_twin"
                    else:
                        cls = "alternate_string_same_stereo_canonical"
                pairs[cls] += 1
                flags.add(cls)
        for flag in flags:
            group_flags[flag] += 1
    return dict(pairs=dict(pairs), groups_with_pair_class=dict(group_flags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1212)
    args = ap.parse_args()
    if args.draws < 100:
        raise ValueError("SKILL_RULE requires at least 100 jitter draws")
    t0 = time.time()
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold_text = (ROOT / "research/r1213/ft/hold_keys.txt").read_text()
    hold = set(hold_text.split())
    assert len(clean) == 116 and clean <= hold
    stored_truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"]
            if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"]
                 if str(r["qk"]) in clean})
    assert set(rows) == clean
    query_df = pd.read_parquet(W / "r5_queries.parquet")
    query_df = query_df[query_df.key.astype(str).isin(clean)]
    truth_smiles = dict(zip(query_df.key.astype(str), query_df.smiles.astype(str)))
    assert set(truth_smiles) == clean

    Q = []
    per_list = []
    group_pair_counts = Counter()
    group_flag_counts = Counter()
    key_mismatch = Counter()
    all_official_truth_mismatch = []
    for qk in sorted(rows):
        r = rows[qk]
        n = len(r["smiles"])
        assert n == len(r["keys"]) == len(r["san"]) and n >= 2
        smis = [str(s) for s in r["smiles"]]
        stored_keys = [str(k) for k in r["keys"]]
        infos = [chem_info(s) for s in smis]
        score = z(r["san"])
        order = [int(i) for i in np.argsort(-score, kind="stable")]
        top = order[:25]
        top_infos = [infos[i] for i in top]
        top_smis = [smis[i] for i in top]
        top_stored = [stored_keys[i] for i in top]
        official_ids = [x["identity"] for x in infos]
        official_k14 = [x["k14"] for x in infos]
        raw14 = [x["raw14"] for x in infos]

        truth_info = chem_info(truth_smiles[qk])
        assert truth_info["identity"] is not None, qk
        if stored_truth[qk] != truth_info["k14"]:
            all_official_truth_mismatch.append(qk)
        truth_mask = np.array([x == truth_info["identity"] for x in official_ids], dtype=bool)
        truth_k14_mask = np.array([x == truth_info["k14"] for x in official_k14], dtype=bool)
        base_indices = top
        fixed_indices = compact_fill(order, infos)
        base_rr, base_rank = first_rr(base_indices, truth_mask)
        fixed_rr, fixed_rank = first_rr(fixed_indices, truth_mask)
        base_rr_k14, base_rank_k14 = first_rr(base_indices, truth_k14_mask)
        fixed_rr_k14, fixed_rank_k14 = first_rr(fixed_indices, truth_k14_mask)
        # Reconcile with the old r5 stored-key convention used by n1_leakfree.
        stored_mask = np.array([k == stored_truth[qk] for k in stored_keys], dtype=bool)
        stored_base_rr, stored_base_rank = first_rr(base_indices, stored_mask)
        stored_fixed_rr, stored_fixed_rank = first_rr(fixed_indices, stored_mask)

        valid_positions = [j for j, x in enumerate(top_infos, 1) if x["valid"]]
        invalid_positions = [j for j, x in enumerate(top_infos, 1) if not x["valid"]]
        k14_groups = defaultdict(list)
        raw_groups = defaultdict(list)
        stored_groups = defaultdict(list)
        exact_groups = defaultdict(list)
        for rank, (i, info) in enumerate(zip(top, top_infos), 1):
            exact_groups[smis[i]].append(rank)
            if info["k14"]:
                k14_groups[info["k14"]].append(dict(rank=rank, smiles=smis[i], info=info))
            if info["raw14"]:
                raw_groups[info["raw14"]].append(rank)
            if stored_keys[i]:
                stored_groups[stored_keys[i]].append(rank)
        dup_k14 = {k: v for k, v in k14_groups.items() if len(v) > 1}
        dup_raw = {k: v for k, v in raw_groups.items() if len(v) > 1}
        dup_stored = {k: v for k, v in stored_groups.items() if len(v) > 1}
        dup_exact = {k: v for k, v in exact_groups.items() if len(v) > 1}
        for key, members in dup_k14.items():
            twin = summarize_groups([members])
            group_pair_counts.update(twin["pairs"])
            group_flag_counts.update(twin["groups_with_pair_class"])
        metric_excess = len(valid_positions) - len(k14_groups)
        raw_excess = sum(x["raw14"] is not None for x in top_infos) - len(raw_groups)
        stored_excess = sum(bool(k) for k in top_stored) - len(stored_groups)
        exact_excess = len(top) - len(exact_groups)
        twin_groups = {k: v for k, v in dup_k14.items() if len({m["smiles"] for m in v}) > 1}
        size2_twins = {k: v for k, v in twin_groups.items() if len(v) == 2}
        rank1_in_dup = bool(top_infos and top_infos[0]["k14"] in dup_k14)
        unique_full = len({x["identity"] for x in infos if x["identity"] is not None})
        post_missing = 25 - len(fixed_indices)
        recoverable_missing = (25 - len(top)) - post_missing
        key_mismatch["pool_rows"] += n
        key_mismatch["pool_official_vs_stored"] += sum(
            bool(info["k14"]) and info["k14"] != sk for info, sk in zip(infos, stored_keys))
        key_mismatch["top_rows"] += len(top)
        key_mismatch["top_official_vs_stored"] += sum(
            bool(info["k14"]) and info["k14"] != sk for info, sk in zip(top_infos, top_stored))
        rec = dict(qk=qk, h=half(qk), pool_n=n, top_n=len(top), missing_slots=25-len(top),
                   invalid_slots=len(invalid_positions), invalid_positions=invalid_positions,
                   exact_duplicate_groups=len(dup_exact), exact_duplicate_excess=exact_excess,
                   raw_ik14_duplicate_groups=len(dup_raw), raw_ik14_duplicate_excess=raw_excess,
                   stored_skey_duplicate_groups=len(dup_stored), stored_skey_duplicate_excess=stored_excess,
                   metric_k14_duplicate_groups=len(dup_k14), metric_k14_duplicate_excess=metric_excess,
                   representation_twin_groups=len(twin_groups), size2_representation_twin_groups=len(size2_twins),
                   rank1_in_metric_duplicate=rank1_in_dup,
                   unique_valid_identities_in_full_pool=unique_full,
                   fixed_n=len(fixed_indices), post_missing_slots=post_missing,
                   recoverable_missing_slots=recoverable_missing,
                   base_rank=base_rank, fixed_rank=fixed_rank, delta_rr=fixed_rr-base_rr,
                   base_rank_k14=base_rank_k14, fixed_rank_k14=fixed_rank_k14,
                   delta_rr_k14=fixed_rr_k14-base_rr_k14,
                   stored_base_rank=stored_base_rank, stored_fixed_rank=stored_fixed_rank,
                   stored_delta_rr=stored_fixed_rr-stored_base_rr,
                   duplicate_metric_groups={k: [m["rank"] for m in v] for k, v in dup_k14.items()})
        per_list.append(rec)
        Q.append(dict(qk=qk, h=half(qk), n=n, score=score, infos=infos,
                      truth_mask=truth_mask, truth_k14_mask=truth_k14_mask,
                      base_indices=base_indices, fixed_indices=fixed_indices,
                      base_rr=base_rr, fixed_rr=fixed_rr))

    # Aggregate audit. 'wasted' is the union of invalid and valid-metric duplicates;
    # exact-string and raw-key duplicates are subsets, not additional slots.
    aggregate = {}
    for field in ("top_n", "missing_slots", "invalid_slots", "exact_duplicate_groups",
                  "exact_duplicate_excess", "raw_ik14_duplicate_groups", "raw_ik14_duplicate_excess",
                  "stored_skey_duplicate_groups", "stored_skey_duplicate_excess",
                  "metric_k14_duplicate_groups", "metric_k14_duplicate_excess",
                  "representation_twin_groups", "size2_representation_twin_groups",
                  "rank1_in_metric_duplicate", "post_missing_slots", "recoverable_missing_slots"):
        aggregate[field] = int(sum(r[field] for r in per_list))
    aggregate.update(
        lists=len(Q), candidate_rows=int(sum(r["top_n"] for r in per_list)),
        short_lists=int(sum(r["top_n"] < 25 for r in per_list)),
        lists_with_invalid=int(sum(r["invalid_slots"] > 0 for r in per_list)),
        lists_with_exact_duplicates=int(sum(r["exact_duplicate_excess"] > 0 for r in per_list)),
        lists_with_raw_ik14_duplicates=int(sum(r["raw_ik14_duplicate_excess"] > 0 for r in per_list)),
        lists_with_stored_skey_duplicates=int(sum(r["stored_skey_duplicate_excess"] > 0 for r in per_list)),
        lists_with_metric_k14_duplicates=int(sum(r["metric_k14_duplicate_excess"] > 0 for r in per_list)),
        lists_with_representation_twins=int(sum(r["representation_twin_groups"] > 0 for r in per_list)),
        lists_with_any_invalid_or_metric_duplicate=int(sum(
            (r["invalid_slots"] + r["metric_k14_duplicate_excess"]) > 0 for r in per_list)),
        invalid_or_metric_duplicate_excess=int(sum(
            r["invalid_slots"] + r["metric_k14_duplicate_excess"] for r in per_list)),
        lists_changed_by_fix=int(sum(r["delta_rr"] != 0 or r["top_n"] != r["fixed_n"] or
                                     r["invalid_slots"] or r["metric_k14_duplicate_excess"]
                                     for r in per_list)),
        lists_still_short_after_fix=int(sum(r["post_missing_slots"] > 0 for r in per_list)),
        twin_pair_counts=dict(group_pair_counts), twin_groups_with_pair_class=dict(group_flag_counts),
        official_vs_stored_key_mismatches=dict(key_mismatch),
        official_vs_stored_truth_key_mismatches=len(all_official_truth_mismatch),
        official_vs_stored_truth_mismatch_qks=all_official_truth_mismatch)

    deltas = np.array([q["fixed_rr"] - q["base_rr"] for q in Q])
    base_rrs = np.array([q["base_rr"] for q in Q])
    fixed_rrs = np.array([q["fixed_rr"] for q in Q])
    halves = np.array([q["h"] for q in Q])
    rng = np.random.default_rng(args.seed)
    boot_idx = rng.integers(0, len(Q), size=(args.bootstrap, len(Q)))
    boot = deltas[boot_idx].mean(axis=1)
    price = dict(
        baseline_mrr25=float(base_rrs.mean()), fixed_mrr25=float(fixed_rrs.mean()),
        delta_mrr25=float(deltas.mean()), delta_units=float(deltas.sum()),
        delta_ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
        improved=int(np.sum(deltas > 1e-12)), hurt=int(np.sum(deltas < -1e-12)),
        neutral=int(np.sum(np.abs(deltas) <= 1e-12)),
        fit_n=int(np.sum(halves == 0)), test_n=int(np.sum(halves == 1)),
        fit_delta_units=float(deltas[halves == 0].sum()), test_delta_units=float(deltas[halves == 1].sum()),
        fit_delta_mrr25=float(deltas[halves == 0].mean()), test_delta_mrr25=float(deltas[halves == 1].mean()),
        fit_baseline_mrr25=float(base_rrs[halves == 0].mean()), test_baseline_mrr25=float(base_rrs[halves == 1].mean()),
        fit_fixed_mrr25=float(fixed_rrs[halves == 0].mean()), test_fixed_mrr25=float(fixed_rrs[halves == 1].mean()),
        key_only_delta_units=float(sum(r["delta_rr_k14"] for r in per_list)),
        stored_key_delta_units=float(sum(r["stored_delta_rr"] for r in per_list)),
        changed_truth_ranks=[dict(qk=r["qk"], h=r["h"], before=r["base_rank"], after=r["fixed_rank"],
                                  delta_rr=r["delta_rr"]) for r in per_list if r["delta_rr"] != 0],
        bootstrap_draws=args.bootstrap)

    # Random score-jitter-alone control, with per-draw fit selection on the same grid.
    jitter_rows = []
    fit_ix = np.flatnonzero(halves == 0)
    test_ix = np.flatnonzero(halves == 1)
    for draw in range(args.draws):
        fit_gains, test_gains, all_gains = [], [], []
        for lam in GRID:
            rr = np.zeros(len(Q))
            for j, q in enumerate(Q):
                noise = z(q["_noise"]) if "_noise" in q else None
                if noise is None:
                    noise = z(rng.standard_normal(q["n"]))
                    q["_noise"] = noise
                # Reuse one noise vector per molecule across the lambda grid in this draw.
                order = [int(i) for i in np.argsort(-(q["score"] + lam * noise), kind="stable")]
                rr[j], _ = first_rr(order[:25], q["truth_mask"])
            d = rr - base_rrs
            fit_gains.append(float(d[fit_ix].mean()))
            test_gains.append(float(d[test_ix].mean()))
            all_gains.append(float(d.mean()))
        best = max(range(len(GRID)), key=lambda i: (fit_gains[i], -GRID[i]))
        jitter_rows.append(dict(draw=draw, lam=GRID[best], fit_delta_mrr25=fit_gains[best],
                                test_delta_mrr25=test_gains[best], all_delta_mrr25=all_gains[best]))
        for q in Q:
            del q["_noise"]
    jt = np.array([r["test_delta_mrr25"] for r in jitter_rows])
    test_arm = price["test_delta_mrr25"]
    jitter = dict(draws=args.draws, seed=args.seed, grid=list(GRID),
                  test_delta_mean=float(jt.mean()), test_delta_median=float(np.median(jt)),
                  test_delta_p95=float(np.quantile(jt, .95)), test_delta_max=float(jt.max()),
                  p_control_ge_fix_test=float((np.sum(jt >= test_arm - 1e-12) + 1) / (len(jt) + 1)),
                  fix_test_delta_mrr25=test_arm, fix_beats_p95=bool(test_arm > np.quantile(jt, .95)),
                  lambda_counts=dict(Counter(str(r["lam"]) for r in jitter_rows)), rows=jitter_rows)
    for q in Q:
        q.pop("infos", None), q.pop("truth_mask", None), q.pop("truth_k14_mask", None)
        q.pop("score", None), q.pop("base_indices", None), q.pop("fixed_indices", None)

    output = dict(
        meta=dict(created_unix=time.time(), seconds=round(time.time()-t0, 2), rdkit=__import__("rdkit").__version__,
                  official_metric=str(F47.relative_to(ROOT)), baseline_order="stable descending z(san), n1_leakfree primary proxy",
                  universe="r5_clean150.parquet intersect research/r1213/ft/hold_keys.txt; 1000-deep row replaces 300-deep",
                  lists=len(Q), hold_keys=len(hold), seed=args.seed,
                  limitation="r5 has no shipped p531r2w final lists, snapshots, ExtLib/VT state, or production fill chain; full scored-pool fill is a proxy, not a replay"),
        audit=aggregate, price=price, jitter=jitter, per_list=per_list)
    out_json = W / "t12_slots_audit.json"
    out_json.write_text(json.dumps(output, indent=1), encoding="utf8")
    lines = [
        f"lists {len(Q)}; candidate rows {aggregate['candidate_rows']}; seconds {output['meta']['seconds']}",
        f"short {aggregate['short_lists']} lists / {aggregate['missing_slots']} missing; after full-pool fill {aggregate['lists_still_short_after_fix']} / {aggregate['post_missing_slots']}",
        f"invalid {aggregate['invalid_slots']} slots in {aggregate['lists_with_invalid']} lists",
        f"official-K14 duplicates {aggregate['metric_k14_duplicate_excess']} excess / {aggregate['metric_k14_duplicate_groups']} groups / {aggregate['lists_with_metric_k14_duplicates']} lists",
        f"raw-IK14 duplicates {aggregate['raw_ik14_duplicate_excess']} excess; stored-skey duplicates {aggregate['stored_skey_duplicate_excess']} excess; exact-string {aggregate['exact_duplicate_excess']} excess",
        f"representation twins {aggregate['representation_twin_groups']} groups in {aggregate['lists_with_representation_twins']} lists; pairs {dict(group_pair_counts)}",
        f"official vs stored key mismatches {dict(key_mismatch)}; truth mismatches {len(all_official_truth_mismatch)}",
        f"MRR {price['baseline_mrr25']:.9f} -> {price['fixed_mrr25']:.9f}; delta {price['delta_mrr25']:+.9f} = {price['delta_units']:+.6f} units CI {price['delta_ci95']}",
        f"W/L/T {price['improved']}/{price['hurt']}/{price['neutral']}; fit/test units {price['fit_delta_units']:+.6f}/{price['test_delta_units']:+.6f}",
        f"key-only units {price['key_only_delta_units']:+.6f}; old stored-key units {price['stored_key_delta_units']:+.6f}",
        f"jitter {args.draws}: test mean {jitter['test_delta_mean']:+.9f} p95 {jitter['test_delta_p95']:+.9f} max {jitter['test_delta_max']:+.9f}; fix test {test_arm:+.9f}; beats {jitter['fix_beats_p95']}",
    ]
    txt = "\n".join(lines) + "\n"
    (W / "t12_slots_audit.txt").write_text(txt, encoding="utf8")
    print(txt, end="")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
