"""Finish the parent-spectrum provenance replay from analysis/outside/logs/codex2.log.

Run from the repository root:
    work/fiora_venv/Scripts/python.exe -u analysis/deepseek/an_parent.py

The replay is CPU-only.  --resume continues the deterministic molecule loop from
analysis/deepseek/work/an_parent_checkpoint.pkl after an interruption.

Repairs to the interrupted here-string required for a faithful v69 replay:
install hooks_v1 (otherwise _derlog stays empty), remove the selected query rows as
c04.py does, scope supports by molecule (parent similarity is query-dependent), and
honor dp_*'s pool-only/fail-closed semantics from derivation.py.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import sys
import time
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "work"
CHECKPOINT = OUT / "an_parent_checkpoint.pkl"
RESULTS = OUT / "an_parent_results.json"
ROWS = OUT / "an_parent_rows.csv"
SUPPORTS = OUT / "an_parent_support.pkl"
REMOVED_LIBS = {"enveda-180", "pluskal_ms2"}
ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+",
    "[M+NH4]+", "[M+K]+", "[M+Cl]-",
]


def atomic_pickle(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def bootstrap_ci(values) -> list[float]:
    rng = np.random.default_rng(261205)
    a = np.asarray(values, dtype=float)
    draws = rng.choice(a, size=(20000, len(a)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def load_simulation_and_queries():
    vals = {}
    tree = ast.parse((ROOT / "kaggle/nb_src/v69/c03s.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("SIM_SET", "SIM_HIDE")
        ):
            vals[node.targets[0].id] = ast.literal_eval(node.value)

    sim = pd.DataFrame(vals["SIM_SET"], columns=["mid", "ik", "key", "src", "smiles"])
    sim["cls1"] = [zlib.crc32(k.encode()) % 1000 < 150 for k in sim.ik]
    sim = sim[sim.src.eq("np")].reset_index(drop=True)
    sim["shard"] = np.arange(len(sim)) % 3
    src = dict(zip(sim.ik, sim.src))

    train_path = ROOT / "data/train.parquet"
    pf = pq.ParquetFile(train_path)
    meta = pq.read_table(
        train_path, columns=["inchikey14", "ingest_lib", "adduct", "num_peaks"]
    ).to_pandas()
    meta["row"] = np.arange(len(meta))
    selected = meta[
        meta.inchikey14.isin(set(sim.ik))
        & meta.adduct.isin(ADDUCTS)
        & meta.num_peaks.ge(3)
    ].copy()
    source = selected.inchikey14.map(src)
    selected = selected[
        np.where(
            source.eq("np"),
            selected.ingest_lib.eq("enveda-np-examples"),
            np.where(
                source.eq("e180"),
                selected.ingest_lib.eq("enveda-180"),
                ~selected.ingest_lib.str.startswith("enveda"),
            ),
        )
    ]
    selected = selected.sample(frac=1.0, random_state=0)
    selected = pd.concat(
        [selected.drop_duplicates(["inchikey14", "adduct"]), selected]
    ).drop_duplicates("row")
    selected = selected.groupby("inchikey14", sort=False).head(6)

    columns = [
        "inchikey14", "ms2_mzs", "ms2_normalized_intensities", "adduct",
        "ionization_mode", "instrument_type", "precursor_mz",
        "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
    ]
    query_parts = []
    offset = 0
    for rg in range(pf.num_row_groups):
        n_rows = pf.metadata.row_group(rg).num_rows
        hits = selected[(selected.row >= offset) & (selected.row < offset + n_rows)]
        if len(hits):
            block = pf.read_row_group(rg, columns=columns).to_pandas()
            indices = hits.row.astype(int).to_numpy() - offset
            part = block.iloc[indices].copy()
            part["row"] = hits.row.to_numpy()
            query_parts.append(part)
        offset += n_rows
    queries = pd.concat(query_parts, ignore_index=True).sort_values(["inchikey14", "row"])
    print(f"queries {len(queries)} molecules {queries.inchikey14.nunique()}", flush=True)
    return vals, sim, meta, selected, queries


def load_pairs():
    parts = []
    for shard in range(3):
        rank = pd.read_parquet(ROOT / f"work/out_v69-fair{shard}/rank_rows.parquet")
        eng = pd.read_parquet(ROOT / f"work/out_v69-fair{shard}/eng1_rows.parquet")
        feature_cols = [c for c in eng.columns if c.startswith("f_")]
        parts.append(
            rank.merge(
                eng[["mid", "key", "shard"] + feature_cols],
                on=["mid", "key", "shard"], how="left", validate="one_to_one",
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    pairs = frame[frame.final_rank.isin([1, 2])].copy()
    pairs.mid = pairs.mid.astype(str)
    r1 = pairs[pairs.final_rank.eq(1)].set_index("mid")
    r2 = pairs[pairs.final_rank.eq(2)].set_index("mid")
    mids = sorted(set(r1.index) & set(r2.index))
    baseline_fire = (
        r2.loc[mids].f_derivation__dp_best_sim_nz.to_numpy()
        > r1.loc[mids].f_derivation__dp_best_sim_nz.to_numpy()
    )
    print(f"pairs {len(mids)} baseline fires {int(baseline_fire.sum())}", flush=True)
    if len(mids) != 234 or int(baseline_fire.sum()) != 36:
        raise RuntimeError("The frozen v69-fair population does not match the task premise")
    return r1, r2, mids


def make_engine(meta, selected, vals, sim):
    code = ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(code / "fe_v4"))
    from casmi import chem
    from casmi.engine import Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    from fe_v4 import hooks_v1
    from fe_v4.fams import derivation

    library = Library(str(ROOT / "work/cache"), verbose=False)
    pool = Pool(
        str(ROOT / "ext/ahmedberatozer__casmi26-v2-pool"),
        load_frag=False, verbose=False,
    )
    train_fp = np.load(
        ROOT / "ext/ahmedberatozer__casmi26-v2-pool/train_fp_sel.npy", mmap_mode="r"
    )
    engine = Engine(library, pool, train_fp, EngineCfg(generate=True), None, verbose=False)
    hooks_v1.install(engine)

    train_meta = pd.read_parquet(
        ROOT / "work/engine1/train_meta.parquet", columns=["inchikey14", "ingest_lib"]
    )
    structs = pd.read_parquet(
        ROOT / "work/cache/train_structs.parquet", columns=["sid", "inchikey14"]
    )
    if not (len(train_meta) == len(meta) == len(library.sid)):
        raise RuntimeError("train/library metadata row counts differ")
    if not train_meta.inchikey14.equals(meta.inchikey14):
        raise RuntimeError("train/library metadata row order differs")

    hide = set(vals["SIM_HIDE"]) - set(sim.loc[sim.cls1, "ik"])
    sid_key = dict(zip(structs.sid.astype(int), structs.inchikey14.astype(str)))
    parent_libs = train_meta.groupby("inchikey14").ingest_lib.apply(set).to_dict()
    spec_drop = train_meta.inchikey14.isin(hide).to_numpy().copy()
    # c04.py removes every selected query row, including class-1 identities left visible.
    spec_drop |= meta.row.isin(set(selected.row.astype(int))).to_numpy()

    # Engine._reps on the c04-filtered library: one representative per
    # (structure, polarity, library), then ascending neutral mass.
    idx = np.where(~spec_drop)[0]
    grp = (
        (library.sid.astype(np.int64) * 2 + (library.mode > 0)) * 16
        + library.lib.astype(np.int64)
    )
    order = np.lexsort((-library.n_clean[idx], grp[idx]))
    sorted_grp = grp[idx][order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_grp[1:] != sorted_grp[:-1]
    rep = idx[order[first]]
    mass_order = np.argsort(library.smass[rep], kind="mergesort")
    rep = rep[mass_order]
    engine.rep = {
        "idx": rep,
        "sid": library.sid[rep],
        "mass": library.smass[rep],
        "mode": library.mode[rep],
        "lib": library.lib[rep],
        "is_np": np.isin(library.lib[rep], np.array([2, 3, 4, 5, 6, 7, 10])),
    }
    print(
        f"engine ready; dropped {int(spec_drop.sum())} spectra "
        f"({int(train_meta.inchikey14.isin(hide).sum())} hidden identities, "
        f"{len(selected)} query rows before overlap)",
        flush=True,
    )
    return engine, library, pool, train_fp, sid_key, parent_libs, chem, hooks_v1, derivation, spec_drop


def spectra_for(rows, chem):
    spectra = []
    for row in rows.itertuples():
        ce = row.collision_energy_ev
        try:
            ce = float(np.nanmean(np.asarray(ce, dtype=float))) if ce is not None and len(ce) else np.nan
        except Exception:
            ce = np.nan
        spectra.append(
            dict(
                mz=np.asarray(row.ms2_mzs, dtype=float),
                it=np.asarray(row.ms2_normalized_intensities, dtype=float),
                mode=1 if str(row.ionization_mode).lower().startswith("pos") else -1,
                adduct=row.adduct,
                prec=float(row.precursor_mz),
                ce=ce,
                ce_n=1,
            )
        )
    target = float(
        np.median(chem.neutral_mass([s["prec"] for s in spectra], [s["adduct"] for s in spectra]))
    )
    return spectra, target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true", help="reuse an_parent_support.pkl")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    vals, sim, meta, selected, queries = load_simulation_and_queries()
    r1, r2, mids = load_pairs()
    mid_of = dict(zip(sim.ik, sim.mid))
    ik_of = {str(v): k for k, v in mid_of.items()}
    truth_smiles = {str(v): str(sm) for sm, v in zip(sim.smiles, sim.mid)}
    query_by_ik = {k: g for k, g in queries.groupby("inchikey14")}
    (
        engine, library, pool, train_fp, sid_key, parent_libs,
        chem, hooks_v1, derivation, spec_drop,
    ) = make_engine(meta, selected, vals, sim)

    support = {mid: {} for mid in mids}
    start_at = 0
    if args.evaluate_only:
        if not SUPPORTS.exists():
            raise FileNotFoundError(SUPPORTS)
        with SUPPORTS.open("rb") as f:
            saved = pickle.load(f)
        if saved.get("mids") != mids:
            raise RuntimeError("Saved-support molecule order does not match")
        support = saved["support"]
        start_at = len(mids)
        print("reusing the complete engine replay", flush=True)
    elif args.resume:
        if not CHECKPOINT.exists():
            raise FileNotFoundError(CHECKPOINT)
        with CHECKPOINT.open("rb") as f:
            checkpoint = pickle.load(f)
        if checkpoint.get("mids") != mids:
            raise RuntimeError("Checkpoint molecule order does not match")
        support = checkpoint["support"]
        start_at = int(checkpoint["next"])
        print(f"resuming at {start_at + 1}/{len(mids)}", flush=True)

    for j in range(start_at, len(mids)):
        mid = mids[j]
        ik = ik_of[mid]
        spectra, target = spectra_for(query_by_ik[ik], chem)
        hooks_v1.reset(engine)
        analogs = engine.analogs(spectra, target, exclude=spec_drop)
        generated = engine.generate(
            analogs, target, set(pool.key[pool.window(target, engine.cfg.ppm_win)])
        )
        local = support[mid]
        for rec in getattr(engine, "_derlog", []):
            sid, sim_value, combo, kind, how, ident = rec
            local.setdefault(ident, []).append((int(sid), float(sim_value), combo))
        for product in generated or []:
            local.setdefault(product["key"], []).append(
                (int(product["parent"]), float(product["sim"]), product.get("combo"))
            )
        done = j + 1
        if done % 25 == 0 or done == len(mids):
            atomic_pickle(
                {"mids": mids, "support": support, "next": done}, CHECKPOINT
            )
            print(
                f"processed {done}/{len(mids)} elapsed {time.time() - started:.1f}s "
                f"derlog {len(getattr(engine, '_derlog', []))}",
                flush=True,
            )

    print(
        f"replay complete; {sum(len(x) for x in support.values())} molecule/candidate keys; "
        f"elapsed {time.time() - started:.1f}s",
        flush=True,
    )
    atomic_pickle({"mids": mids, "support": support}, SUPPORTS)

    bits = pool.bits
    fp_cache: dict[int, np.ndarray] = {}
    truth_fp_cache: dict[str, np.ndarray] = {}
    tan_cache: dict[tuple[int, str], float] = {}

    def parent_fp(sid: int) -> np.ndarray:
        if sid not in fp_cache:
            # Lazy unpacking is numerically identical to the logged script's full
            # unpack but avoids a roughly 2.8 GB temporary array.
            fp_cache[sid] = np.unpackbits(train_fp[sid])[:pool.nbits]
        return fp_cache[sid]

    def truth_fp(mid: str) -> np.ndarray:
        if mid not in truth_fp_cache:
            truth_fp_cache[mid] = chem.raw_fingerprint(truth_smiles[mid])[bits].astype(np.uint8)
        return truth_fp_cache[mid]

    def tanimoto(sid: int, mid: str) -> float:
        key = (sid, mid)
        if key not in tan_cache:
            a = parent_fp(sid)
            b = truth_fp(mid)
            inter = float((a * b).sum())
            denominator = float(a.sum() + b.sum() - inter)
            tan_cache[key] = inter / denominator if denominator else 0.0
        return tan_cache[key]

    all_support = {}
    for mid in mids:
        all_support[mid] = {}
        for key in {str(r1.loc[mid, "key"]), str(r2.loc[mid, "key"])}:
            items = []
            for sid, sim_value, combo in support[mid].get(key, []):
                try:
                    delta_mass = abs(float(derivation._combo_mass(combo)))
                except Exception:
                    delta_mass = 0.0
                items.append(
                    (
                        sid,
                        sim_value,
                        parent_libs.get(sid_key.get(sid, ""), set()),
                        tanimoto(sid, mid),
                        delta_mass >= 0.01,
                    )
                )
            all_support[mid][key] = items

    def best(items, mode: str) -> float:
        eligible = [
            x for x in items
            if x[4]
            and (
                mode == "all"
                or (mode == "cold" and not (x[2] & REMOVED_LIBS))
                or (mode == "tan" and x[3] < 0.7)
            )
        ]
        return max([x[1] for x in eligible], default=0.0)

    results = {
        "protocol": {
            "n_molecules": len(mids),
            "bootstrap_draws": 20000,
            "bootstrap_seed": 261205,
            "removed_libraries": sorted(REMOVED_LIBS),
            "tanimoto_cutoff": 0.7,
            "query_rows_excluded": True,
            "supports_scoped_by_molecule": True,
            "recording_hooks_installed": True,
            "dp_pool_candidates_only": True,
            "missing_engine1_features_fail_closed": True,
            "elapsed_seconds_this_invocation": None,
            "full_replay_log": "analysis/deepseek/work/an_parent_run.log",
        },
        "arms": {},
    }
    audit_rows = []
    for mode in ["all", "cold", "tan"]:
        fires = wins = losses = 0
        deltas = []
        for mid in mids:
            k1 = str(r1.loc[mid, "key"])
            k2 = str(r2.loc[mid, "key"])
            gen1 = float(r1.loc[mid, "f_is_gen"])
            gen2 = float(r2.loc[mid, "f_is_gen"])
            # derivation.compute writes dp_* only for pool candidates. Generated
            # candidates carry zero; candidates absent from eng1_rows fail closed.
            v1 = None if not np.isfinite(gen1) else 0.0 if gen1 > 0 else best(all_support[mid][k1], mode)
            v2 = None if not np.isfinite(gen2) else 0.0 if gen2 > 0 else best(all_support[mid][k2], mode)
            fired = v1 is not None and v2 is not None and v2 > v1
            truth1 = bool(r1.loc[mid, "is_truth"])
            truth2 = bool(r2.loc[mid, "is_truth"])
            fires += int(fired)
            wins += int(fired and truth2)
            losses += int(fired and truth1)
            delta = 0.5 if fired and truth2 else -0.5 if fired and truth1 else 0.0
            deltas.append(delta)
            audit_rows.append(
                {
                    "mid": mid, "arm": mode, "rank1_key": k1, "rank2_key": k2,
                    "rank1_support": v1, "rank2_support": v2, "fired": fired,
                    "rank1_is_truth": truth1, "rank2_is_truth": truth2, "delta": delta,
                }
            )
        arm = {
            "fired": fires,
            "W": wins,
            "L": losses,
            "dMRR": float(np.mean(deltas)),
            "CI95": bootstrap_ci(deltas),
            "board_dMRR_at_2pct_transfer": float(np.mean(deltas)) * 0.02,
            "board_CI95_at_2pct_transfer": [x * 0.02 for x in bootstrap_ci(deltas)],
        }
        results["arms"][mode] = arm
        print(mode, arm, flush=True)

    # The saved-feature arm is an independent reproduction check, not a filtered arm.
    saved_deltas = []
    saved_fire_by_mid = {}
    saved_wins = saved_losses = saved_fires = 0
    for mid in mids:
        fired = bool(
            float(r2.loc[mid, "f_derivation__dp_best_sim_nz"])
            > float(r1.loc[mid, "f_derivation__dp_best_sim_nz"])
        )
        truth1 = bool(r1.loc[mid, "is_truth"])
        truth2 = bool(r2.loc[mid, "is_truth"])
        saved_fire_by_mid[mid] = fired
        saved_fires += int(fired)
        saved_wins += int(fired and truth2)
        saved_losses += int(fired and truth1)
        saved_deltas.append(0.5 if fired and truth2 else -0.5 if fired and truth1 else 0.0)
    results["saved_feature_check"] = {
        "fired": saved_fires, "W": saved_wins, "L": saved_losses,
        "dMRR": float(np.mean(saved_deltas)), "CI95": bootstrap_ci(saved_deltas),
        "replay_matches_fired_W_L": (
            saved_fires == results["arms"]["all"]["fired"]
            and saved_wins == results["arms"]["all"]["W"]
            and saved_losses == results["arms"]["all"]["L"]
        ),
    }
    replay_fire = {row["mid"]: bool(row["fired"]) for row in audit_rows if row["arm"] == "all"}
    feature_errors = []
    for mid in mids:
        for row in (r1.loc[mid], r2.loc[mid]):
            generated_flag = float(row["f_is_gen"])
            saved_value = float(row["f_derivation__dp_best_sim_nz"])
            if generated_flag == 0 and np.isfinite(saved_value):
                replay_value = best(all_support[mid][str(row["key"])], "all")
                feature_errors.append(abs(replay_value - saved_value))
    results["saved_feature_check"].update(
        {
            "fire_mismatch_mids": [mid for mid in mids if replay_fire[mid] != saved_fire_by_mid[mid]],
            "pool_feature_values_checked": len(feature_errors),
            "pool_feature_values_mismatched": int(sum(x >= 1e-5 for x in feature_errors)),
            "pool_feature_max_abs_error": float(max(feature_errors, default=0.0)),
        }
    )

    provenance = Counter()
    provenance_parents = set()
    provenance_molecules = set()
    provenance_instances = 0
    unmatched_fired = []
    for mid in mids:
        k2 = str(r2.loc[mid, "key"])
        baseline_fired = bool(
            float(r2.loc[mid, "f_derivation__dp_best_sim_nz"])
            > float(r1.loc[mid, "f_derivation__dp_best_sim_nz"])
        )
        if not baseline_fired:
            continue
        matched = 0
        for sid, sim_value, libs, tan, nonzero in all_support[mid][k2]:
            if nonzero and abs(sim_value - float(r2.loc[mid, "f_derivation__dp_best_sim_nz"])) < 1e-5:
                provenance.update(libs)
                provenance_parents.add(sid)
                provenance_molecules.add(mid)
                provenance_instances += 1
                matched += 1
        if not matched:
            unmatched_fired.append(mid)
    results["provenance"] = {
        "definition": "library mentions on nonzero-delta rank-2 supports matching the saved best score within 1e-5, over baseline-fired molecules",
        "library_mentions": dict(provenance.most_common()),
        "support_instances": provenance_instances,
        "unique_parent_structures": len(provenance_parents),
        "molecules_with_matched_support": len(provenance_molecules),
        "baseline_fired_without_matched_support": unmatched_fired,
    }
    results["protocol"]["elapsed_seconds_this_invocation"] = time.time() - started
    print("provenance", results["provenance"], flush=True)
    print("saved feature check", results["saved_feature_check"], flush=True)

    pd.DataFrame(audit_rows).to_csv(ROWS, index=False)
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if CHECKPOINT.exists():
        CHECKPOINT.unlink()
    print(f"wrote {RESULTS} and {ROWS}", flush=True)


if __name__ == "__main__":
    main()
