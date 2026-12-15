"""Validation replay of the a511 v8 mass rank-1 rule.

Quoted notebook source (zero-based cell 20, lines 449-461):
    if (len(_l) >= 2 and V8_LIB.get(_mid, 0.0) < _m_lib_tau and _l[0] in ppm
            and abs(ppm[_l[0]] - _m_center) > _m_lead_off):
        for _s in _l[1:3]:
            if _s in ppm and abs(ppm[_s] - _m_center) <= _m_free:
                _l = [_s] + [x for x in _l if x != _s]
                _moves += 1
                break
and cell 20, lines 374-403: neutral mass = median of (precursor_mz - adduct shift),
ppm = (candidate exact mass - neutral) / neutral * 1e6, center=-1.5, free=3.0.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from r1prec_common import (
    ROOT, cohort, neutral_masses, panel, simulation_queries, summarize_thresholds, validation_keys,
)

OUT = ROOT / "analysis/deepseek"
CENTER, FREE = -1.5, 3.0
LEAD_OFFS = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
LIB_TAUS = [0.80, 0.85, 0.90, 0.95, 1.01]
RDLogger.DisableLog("rdApp.*")


def exact_mw(smi: str) -> float | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        return float(Descriptors.ExactMolWt(mol)) if mol is not None else None
    except Exception:
        return None


def main() -> None:
    validation = validation_keys()
    query = simulation_queries(validation)
    neutral = neutral_masses(query)
    items = panel(validation, set(neutral))
    print("validation structures", len(validation), "query molecules", len(neutral), "deduplicated lists", len(items), flush=True)

    run_rows, fire_rows = [], []
    for item in items:
        key = item["query_ik"]
        candidates = []
        for smi, is_truth in zip(item["smiles"], item["truths"]):
            mw = exact_mw(smi)
            ppm = (mw - neutral[key]) / neutral[key] * 1e6 if mw is not None and neutral[key] > 0 else None
            candidates.append(dict(smiles=smi, ppm=ppm, is_truth=is_truth))
        for lead_off in LEAD_OFFS:
            _apply(run_rows, fire_rows, item, candidates, lead_off, 0.90, "lead_off")
        for lib_tau in LIB_TAUS:
            _apply(run_rows, fire_rows, item, candidates, 5.0, lib_tau, "lib_tau")
        print(item["run"], item["mid"], "candidates", len(candidates), flush=True)

    runs = pd.DataFrame(run_rows)
    fires = pd.DataFrame(fire_rows)
    runs.to_csv(OUT / "r1prec_mass_thresholds.csv", index=False)
    fires.to_csv(OUT / "r1prec_mass_fires.csv", index=False)
    summary = summarize_thresholds(runs, "lead_off")
    summary["coverage"] = {
        "validation_structures": len(validation),
        "query_molecules": len(neutral),
        "deduplicated_lists": len(items),
        "fair_lists": sum("fair" in item["run"] for item in items),
        "fair_class2_lists": sum("fair" in item["run"] and not item["cls1"] for item in items),
        "note": "One list per truth key (v69-fair > v66 > v65 > v62), not repeated pipeline versions.",
    }
    (OUT / "r1prec_mass_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _apply(run_rows, fire_rows, item, candidates, threshold, value, sweep):
    lib_tau = value if sweep == "lib_tau" else 0.90
    lead_off = threshold
    old = candidates[0]
    fired = False
    new = old
    if len(candidates) >= 2 and item["lib_max"] < lib_tau and old["ppm"] is not None and abs(old["ppm"] - CENTER) > lead_off:
        for challenger in candidates[1:3]:
            if challenger["ppm"] is not None and abs(challenger["ppm"] - CENTER) <= FREE:
                fired, new = True, challenger
                break
    old_correct, new_correct = old["is_truth"], new["is_truth"]
    run_rows.append(dict(
        run=item["run"], mid=item["mid"], key=item["key"], sweep=sweep, threshold=threshold, value=value,
        fired=fired, old_correct=old_correct, new_correct=new_correct,
        fix=fired and not old_correct and new_correct,
        break_=fired and old_correct and not new_correct,
        lib_max=item["lib_max"], old_ppm=old["ppm"], new_ppm=new["ppm"] if fired else None,
        fair=bool("fair" in item["run"]), cls1=item["cls1"], cohort=cohort(item),
    ))
    if fired:
        fire_rows.append(dict(run=item["run"], mid=item["mid"], key=item["key"], sweep=sweep,
                              threshold=threshold, value=value, old_smiles=old["smiles"], new_smiles=new["smiles"],
                              old_correct=old_correct, new_correct=new_correct, lib_max=item["lib_max"],
                              old_ppm=old["ppm"], new_ppm=new["ppm"], cls1=item["cls1"]))


if __name__ == "__main__":
    main()
