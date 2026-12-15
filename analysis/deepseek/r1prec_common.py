"""Shared, exact simulation-panel construction for r1prec mass and APRIOR.

* Validation membership: sim_truth.key == sanpier molecules.key (validation).
* Spectra join: raw sim_truth.ik == train.inchikey14.
* Submitted candidates: sub_rank <= 25 (final_rank only as a fallback).
* One panel entry per truth key, preferring v69-fair > v66 > v65 > v62 to avoid
  counting repeated v62/v65/v66 versions as independent validation observations.
* Query spectra reproduce kaggle/nb_src/v69/c04.py lines 23-34.
"""
from __future__ import annotations

from pathlib import Path
import ast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SIM_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"}
RUN_PRIORITY = {"out_v69-fair": 400, "out_v66": 300, "out_v65": 200, "out_v62": 100}


def validation_keys() -> set[str]:
    split = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet")
    return set(split.loc[split.split == "validation", "key"].astype(str))


def query_spectra(validation: set[str], sim_src: str | None = None, families: tuple[str, ...] = ("out_v62", "out_v65", "out_v66")) -> pd.DataFrame:
    """Reproduce c04's query picks for the evaluation identities only.

    The random permutation must be over the complete simulation family population,
    not just validation molecules. v69-far uses SIM_SRC='np'; other families use all sources.
    """
    tree = ast.parse((ROOT / "kaggle/nb_src/v69/c03s.py").read_text(encoding="utf-8"))
    sim_rows = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SIM_SET" for t in node.targets):
            sim_rows = ast.literal_eval(node.value)
            break
    if sim_rows is None:
        raise RuntimeError("SIM_SET not found in c03s.py")
    sim = pd.DataFrame(sim_rows, columns=["mid", "ik", "key", "src", "smiles"])
    if sim_src is not None:
        sim = sim[sim.src == sim_src]
    src_of = dict(zip(sim.ik, sim.src))

    frame = pq.read_table(
        ROOT / "data/train.parquet",
        columns=["inchikey14", "ingest_lib", "adduct", "num_peaks", "precursor_mz"],
    ).to_pandas()
    frame["row"] = np.arange(len(frame))
    chosen = frame[
        frame.inchikey14.isin(set(sim.ik))
        & frame.adduct.isin(SIM_ADDUCTS)
        & (frame.num_peaks >= 3)
    ].copy()
    sources = chosen.inchikey14.map(src_of)
    chosen = chosen[
        np.where(
            sources == "np",
            chosen.ingest_lib == "enveda-np-examples",
            np.where(sources == "e180", chosen.ingest_lib == "enveda-180", ~chosen.ingest_lib.str.startswith("enveda")),
        )
    ]
    chosen = chosen.sample(frac=1.0, random_state=0)
    chosen = pd.concat([chosen.drop_duplicates(["inchikey14", "adduct"]), chosen]).drop_duplicates("row")
    chosen = chosen.groupby("inchikey14", sort=False).head(6).copy()
    chosen["nm"] = pd.to_numeric(chosen.precursor_mz, errors="coerce") - chosen.adduct.map(ADDUCT_DELTA)
    chosen = chosen[np.isfinite(chosen.nm) & (chosen.nm > 50)]
    return chosen


def simulation_queries(validation: set[str]) -> pd.DataFrame:
    """Return c04-faithful rows for every run, with v69-far's NP-only set taking precedence."""
    fair = query_spectra(validation, sim_src="np", families=("out_v69-fair",))
    v66 = query_spectra(validation, families=("out_v66",))
    v65 = query_spectra(validation, families=("out_v65",))
    v62 = query_spectra(validation, families=("out_v62",))
    covered = set(fair.inchikey14)
    parts = [fair]
    for frame in (v66, v65, v62):
        parts.append(frame[~frame.inchikey14.isin(covered)])
        covered |= set(frame.inchikey14)
    return pd.concat(parts, ignore_index=True)


ADDUCT_DELTA = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+CHO2]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003289,
    "[M+CH3COO]-": 59.013851,
}


def neutral_masses(query: pd.DataFrame) -> dict[str, float]:
    return query.groupby("inchikey14").nm.median().to_dict()


def observed_adducts(query: pd.DataFrame) -> dict[str, set[str]]:
    return query.groupby("inchikey14").adduct.agg(lambda s: set(map(str, s))).to_dict()


def panel(validation: set[str], usable_ik: set[str]) -> list[dict]:
    """Return one truth-labelled, submitted candidate list per validation truth key."""
    selected: dict[str, dict] = {}
    for directory in sorted((ROOT / "work").glob("out_v*")):
        rr_path, st_path = directory / "rank_rows.parquet", directory / "sim_truth.csv"
        if not rr_path.exists() or not st_path.exists():
            continue
        truth = pd.read_csv(st_path)
        truth = truth[truth.key.astype(str).isin(validation) & truth.ik.astype(str).isin(usable_ik)]
        if truth.empty:
            continue
        rr = pd.read_parquet(rr_path)
        rr = rr.merge(
            truth[["mid", "key", "ik", "src", "cls1"]].rename(
                columns={"key": "truth_key", "ik": "query_ik", "src": "truth_src", "cls1": "truth_cls1"}
            ),
            on="mid", how="inner",
        )
        order_col = "sub_rank" if "sub_rank" in rr.columns else "final_rank"
        rr = rr[rr[order_col] <= 25]
        priority = next((score for prefix, score in RUN_PRIORITY.items() if directory.name.startswith(prefix)), 0)
        for mid, group in rr.groupby("mid", sort=False):
            group = group.sort_values(order_col)
            truth_key = str(group.truth_key.iloc[0])
            item = dict(
                run=directory.name,
                mid=str(mid),
                key=truth_key,
                query_ik=str(group.query_ik.iloc[0]),
                src=str(group.truth_src.iloc[0]),
                cls1=bool(group.truth_cls1.iloc[0]),
                lib_max=float(group.lib_max.iloc[0]),
                smiles=group.smiles.tolist(),
                truths=group.is_truth.astype(bool).tolist(),
                priority=priority,
            )
            if truth_key not in selected or priority > selected[truth_key]["priority"]:
                selected[truth_key] = item
    return sorted(selected.values(), key=lambda item: item["key"])


def cohort(item: dict) -> str:
    if "fair" not in item["run"]:
        return "all"
    return "fair_class1" if item["cls1"] else "fair_class2"


def summarize_thresholds(runs: pd.DataFrame, sweep_name: str) -> dict:
    out = {}
    runs = runs.assign(setting=np.where(runs.sweep == sweep_name, runs.threshold, runs.value))
    for (sweep, setting, cohort_name), group in runs.groupby(["sweep", "setting", "cohort"]):
        fired = group[group.fired]
        key = f"{sweep}={setting:g}|{cohort_name}"
        out[key] = dict(
            n_lists=int(len(group)), fires=int(group.fired.sum()),
            fire_rate=round(float(group.fired.mean()), 6),
            old_correct_on_fires=int(fired.old_correct.sum()),
            new_correct_on_fires=int(fired.new_correct.sum()),
            new_precision=round(float(fired.new_correct.mean()), 6) if len(fired) else None,
            old_precision_on_fires=round(float(fired.old_correct.mean()), 6) if len(fired) else None,
            fixes=int(group.fix.sum()), breaks=int(group.break_.sum()),
            net_correct_delta=int(group.new_correct.sum() - group.old_correct.sum()),
            unique_fire_truths=int(fired.key.nunique()),
            unique_correct_new_truths=int(fired.loc[fired.new_correct, "key"].nunique()),
        )
    return out
