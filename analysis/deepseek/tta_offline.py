"""Leakage-restricted, no-LB check of kaggle/p500/tta_cell.py on the NP panel.

The deployed v80 final refit saw all 250 panel identities.  We therefore load its
best-validation checkpoint and restrict the check to the 18 identities in the
public kit's molecular validation split: 5 library-sure pseudo-labels, 13 held-out
molecules.  The full 64/186 panel split would be leaky and is not reported as clean.

Run: py -3.14 -B -X utf8 analysis/deepseek/tta_offline.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark"
V80 = ROOT / "branch_p540/popwenman_v80/casmi_spectrum_model_ours_v80"
CELL = ROOT / "kaggle/p500/tta_cell.py"
WORK = ROOT / "analysis/deepseek/work"


def load_cell():
    """Execute only the cell's commit-dry path, then reuse its exact model functions."""
    module_root = WORK / "tta_module"
    module_root.mkdir(parents=True, exist_ok=True)
    scope = {"__name__": "tta_cell_offline", "ROOT": str(module_root), "IS_RERUN": False}
    exec(compile(CELL.read_text(encoding="utf-8"), str(CELL), "exec"), scope)
    return scope


def main_list(frame, topn=60, mu=0.15):
    """Published main-list rule: top-60 distinct, generated fixed, z(ranker)+mu*pop."""
    frame = frame.sort_values("rank", kind="stable")
    distinct = frame[~frame.candidate_key.duplicated()].head(topn).copy()
    if len(distinct) < 2:
        return distinct
    score = distinct.ranker_score.to_numpy(dtype=np.float64)
    z = (score - score.mean()) / (score.std() + 1e-9)
    generated = distinct.pool_row.to_numpy() < 0
    popularity = np.where(generated, 0.0, distinct.popularity.to_numpy(dtype=np.float64))
    fused = z + mu * popularity
    order = np.empty(len(distinct), dtype=np.int64)
    pool_positions = np.where(~generated)[0]
    order[generated] = np.where(generated)[0]
    order[~generated] = pool_positions[np.argsort(-fused[~generated], kind="stable")]
    return distinct.iloc[order]


def structure_maps(clean_keys):
    structures = pd.read_parquet(ROOT / "analysis/formula_eval/cache/panel_structures.parquet",
                                 columns=["key", "smiles"])
    by_key = dict(zip(structures.key.astype(str), structures.smiles.astype(str)))
    pool = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                           columns=["key", "smiles"])
    pool_by_key = dict(zip(pool.key.astype(str), pool.smiles.astype(str)))
    # Direct pool_row/pid is authoritative; key maps are for generated rows and aliases.
    return by_key, pool_by_key, pool.smiles.astype(str).tolist()


def spectra_by_panel_key(panel_keys):
    aliases = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/train_structs.parquet",
                              columns=["inchikey14", "key"])
    raw_to_key = dict(zip(aliases.inchikey14.astype(str), aliases.key.astype(str)))
    columns = ["ingest_lib", "inchikey14", "ionization_mode", "adduct", "precursor_mz",
               "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    train = pd.read_parquet(ROOT / "data/train.parquet", columns=columns,
                            filters=[("ingest_lib", "=", "enveda-np-examples")])
    train["molecule"] = train.inchikey14.astype(str).map(raw_to_key)
    train = train[train.molecule.isin(panel_keys)]
    missing = set(panel_keys) - set(train.molecule)
    if missing:
        raise AssertionError(f"Missing panel spectra: {sorted(missing)}")
    return {str(mid): frame for mid, frame in train.groupby("molecule", sort=False)}


def resolve_entries(frame, by_key, pool_by_key, pool_smiles):
    entries = []
    for row in frame.itertuples(index=False):
        key = str(row.candidate_key)
        pid = int(row.pool_row)
        smiles = pool_smiles[pid] if pid >= 0 else by_key.get(key) or pool_by_key.get(key)
        entries.append({"key": key, "smiles": smiles, "is_truth": bool(row.is_truth),
                        "lib_max": float(row.lib_max), "pool_row": pid})
    return entries


def resolvable(entries, features, cfg, cache):
    """Resolve candidate SMILES and kit fingerprints; retain truth flags for evaluation."""
    output = []
    for entry in entries:
        smiles = entry["smiles"]
        if not isinstance(smiles, str) or not smiles:
            continue
        try:
            if smiles not in cache:
                cache[smiles] = features.structure(smiles, cfg["fp_bits"])[-1].astype(np.float32)
        except (ValueError, TypeError):
            continue
        output.append(entry)
    return output


def prepare(mid, entries, query, cell, features, cfg, fp_cache):
    smiles = [entry["smiles"] for entry in entries]
    if len(set(smiles)) != len(smiles):
        raise ValueError(f"{mid}: duplicate raw SMILES")
    item = cell["_tta_prepare"](mid, smiles, query, features, cfg, fp_cache)
    item["positive"] = 0
    return item


def fused_hit(entries, scores, cell, alpha):
    order = cell["_tta_fused_order"](scores, alpha=alpha)
    winner = entries[int(order[0])]
    return int(winner["is_truth"]), winner["key"]


def bootstrap_delta(differences, seed, resamples):
    differences = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(differences)
    # Chunk to avoid a large resamples x n temporary when this is reused on the full panel.
    draws = []
    for start in range(0, resamples, 1000):
        count = min(1000, resamples - start)
        indices = rng.integers(0, n, size=(count, n))
        draws.append(differences[indices].mean(axis=1))
    draws = np.concatenate(draws)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output", default=str(ROOT / "analysis/deepseek/tta_offline_results.json"))
    parser.add_argument("--per-molecule", default=str(ROOT / "analysis/deepseek/tta_offline_per_molecule.csv"))
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    cell = load_cell()

    split = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
                            columns=["key", "split"])
    panel_keys = set(pd.read_parquet(PANEL / "panel.parquet", columns=["molecule"]).molecule.astype(str))
    clean_keys = sorted(set(split.loc[split.split.eq("validation"), "key"].astype(str)) & panel_keys)
    if len(clean_keys) != 18:
        raise AssertionError(f"Expected the documented 18 clean panel keys, got {len(clean_keys)}")
    all_main = pd.read_parquet(PANEL / "main_candidates.parquet",
                               filters=[("scenario", "=", "reference_in_other_libraries")])
    main = all_main[all_main.molecule.isin(clean_keys)]
    full_groups = {str(mid): frame for mid, frame in all_main.groupby("molecule", sort=False)}
    full_sure = {mid for mid, frame in full_groups.items() if float(frame.lib_max.max()) >= 0.90}
    full_pseudo_correct = sum(bool(main_list(full_groups[mid]).iloc[0].is_truth) for mid in sorted(full_sure))
    query = spectra_by_panel_key(set(clean_keys))
    by_key, pool_by_key, pool_smiles = structure_maps(set(clean_keys))

    device = torch.device("cpu")
    model, features, cfg = cell["_tta_load_model"](V80, device, checkpoint="best_validation_model.pt")
    n_parameters = sum(p.numel() for p in model.parameters())
    fp_cache = {}
    groups = {str(mid): frame for mid, frame in main.groupby("molecule", sort=False)}
    records = {}
    for mid in clean_keys:
        entries = resolve_entries(main_list(groups[mid]).head(25), by_key, pool_by_key, pool_smiles)
        lib_max = float(groups[mid].lib_max.max())
        records[mid] = {"entries": entries, "sure": lib_max >= 0.90, "lib_max": lib_max}
    sure_ids = [mid for mid in clean_keys if records[mid]["sure"]]
    rest_ids = [mid for mid in clean_keys if not records[mid]["sure"]]
    print(f"[offline] clean split: {len(sure_ids)} pseudo / {len(rest_ids)} rest", flush=True)

    train_items = []
    pseudo_rows = []
    for mid in sure_ids:
        entries = records[mid]["entries"]
        resolved = resolvable(entries, features, cfg, fp_cache)
        if not resolved or not resolved[0]["smiles"]:
            continue
        try:
            item = prepare(mid, resolved, query, cell, features, cfg, fp_cache)
        except (ValueError, TypeError) as exc:
            print(f"[offline] pseudo skipped {mid}: {exc}", flush=True)
            continue
        train_items.append(item)
        pseudo_rows.append({"molecule": mid, "lib_max": records[mid]["lib_max"],
                            "pseudo_label": resolved[0]["key"], "pseudo_correct": int(resolved[0]["is_truth"]),
                            "resolved_candidates": len(resolved), "spectra": len(item["lengths"])})
    if len(train_items) != 5:
        raise AssertionError(f"Expected all 5 clean pseudo-labels, got {len(train_items)}")

    evaluation = {}
    for mid in rest_ids:
        entries = records[mid]["entries"]
        incumbent_hit = int(entries[0]["is_truth"]) if entries else 0
        incumbent_key = entries[0]["key"] if entries else None
        row = {"molecule": mid, "lib_max": records[mid]["lib_max"],
               "incumbent_hit": incumbent_hit, "incumbent_key": incumbent_key,
               "unadapted_hit": incumbent_hit, "adapted_hit": incumbent_hit,
               "unadapted_key": incumbent_key, "adapted_key": incumbent_key,
               "scored": 0, "reason": "top-five-not-resolvable", "spectra": 0,
               "candidates": len(entries), "truth_in_list": int(any(e["is_truth"] for e in entries))}
        # If any top-five candidate is unresolved, both neural arms conservatively keep the incumbent.
        if all(isinstance(entry["smiles"], str) and entry["smiles"] for entry in entries[:5]):
            resolved = resolvable(entries, features, cfg, fp_cache)
            top_keys = [entry["key"] for entry in entries[:5]]
            if len(resolved) >= 2 and all(key in {entry["key"] for entry in resolved} for key in top_keys):
                try:
                    item = prepare(mid, resolved, query, cell, features, cfg, fp_cache)
                    evaluation[mid] = (item, resolved)
                    row.update(scored=1, reason="ok", spectra=len(item["lengths"]))
                except (ValueError, TypeError) as exc:
                    row["reason"] = str(exc)[:200]
        evaluation.setdefault(mid, None)
        # Store row separately; evaluation[mid] is replaced below by a record dictionary.
        records[mid]["eval_row"] = row
        records[mid]["eval_data"] = evaluation[mid]

    # Unadapted control: exactly the same fusion and candidate lists as the adapted arm.
    for mid in rest_ids:
        data = records[mid]["eval_data"]
        if data is None:
            continue
        item, entries = data
        scores = cell["_tta_score"](model, cfg, item, device)
        hit, key = fused_hit(entries, scores, cell, args.alpha)
        records[mid]["eval_row"].update(unadapted_hit=hit, unadapted_key=key)
    print(f"[offline] unadapted scoring done {time.monotonic() - started:.1f}s", flush=True)

    history, n_trainable = cell["_tta_adapt"](model, cfg, train_items, device, args.epochs, args.lr,
                                               time.monotonic() + 3600, seed=args.seed)
    for mid in rest_ids:
        data = records[mid]["eval_data"]
        if data is None:
            continue
        item, entries = data
        scores = cell["_tta_score"](model, cfg, item, device)
        hit, key = fused_hit(entries, scores, cell, args.alpha)
        records[mid]["eval_row"].update(adapted_hit=hit, adapted_key=key)

    rows = [records[mid]["eval_row"] for mid in rest_ids]
    frame = pd.DataFrame(rows)
    n = len(frame)
    differences = frame.adapted_hit.to_numpy() - frame.unadapted_hit.to_numpy()
    incumbent_differences = frame.adapted_hit.to_numpy() - frame.incumbent_hit.to_numpy()
    result = {
        "protocol": "v80 best-validation checkpoint; 18/250 panel identities clean for this checkpoint; paired rank-1 on the 13 non-library-sure molecules",
        "leakage": "The final v80 and public v1 refits saw all 250. The 232 train-split panel identities are excluded; no full-panel clean claim is made.",
        "incumbent_leakage": "The published main ranker/feature resources may have seen the panel; the incumbent order is a replay control, not clean full-pipeline generalization.",
        "model": "popwenman v80 best_validation_model.pt (epoch 52 holdout)",
        "n_panel": 250, "n_clean_for_checkpoint": len(clean_keys),
        "full_panel_descriptive_only": {"n_library_sure": len(full_sure),
                                        "n_rest": len(full_groups) - len(full_sure),
                                        "pseudo_label_correct": int(full_pseudo_correct),
                                        "note": "Split/label quality only; no leaky full-panel adaptation metric is reported."},
        "n_pseudo": len(train_items), "n_rest": n,
        "n_scored_rest": int(frame.scored.sum()),
        "pseudo_label_correct": int(sum(row["pseudo_correct"] for row in pseudo_rows)),
        "pseudo_spectra": int(sum(row["spectra"] for row in pseudo_rows)),
        "rest_spectra": int(sum(len(query[mid]) for mid in rest_ids)),
        "rest_spectra_neural_scored": int(sum(row["spectra"] for row in rows)),
        "parameters": n_parameters, "trainable_parameters": n_trainable,
        "epochs": args.epochs, "lr": args.lr, "fusion_alpha": args.alpha,
        "loss_history": history,
        "incumbent_rank1": float(frame.incumbent_hit.mean()),
        "unadapted_fused_rank1": float(frame.unadapted_hit.mean()),
        "adapted_fused_rank1": float(frame.adapted_hit.mean()),
        "delta_adapted_minus_unadapted": float(differences.mean()),
        "delta_ci95": bootstrap_delta(differences, args.seed, args.bootstrap),
        "delta_adapted_minus_incumbent": float(incumbent_differences.mean()),
        "delta_incumbent_ci95": bootstrap_delta(incumbent_differences, args.seed + 1, args.bootstrap),
        "fixes_vs_unadapted": int((differences > 0).sum()), "breaks_vs_unadapted": int((differences < 0).sum()),
        "fixes_vs_incumbent": int((incumbent_differences > 0).sum()),
        "breaks_vs_incumbent": int((incumbent_differences < 0).sum()),
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed, "unit": "molecule", "method": "paired percentile"},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "pseudo_rows": pseudo_rows,
        "caveat": "Five pseudo-labels and 13 evaluation molecules are far too few for a deployment decision; the CI is descriptive, not evidence of LB transfer.",
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    frame.to_csv(args.per_molecule, index=False)
    print("[offline] " + json.dumps({k: v for k, v in result.items() if k not in ("pseudo_rows", "loss_history")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
