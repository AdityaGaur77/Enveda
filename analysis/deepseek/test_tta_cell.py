"""End-to-end safety checks for the standalone appended TTA cell (no Kaggle)."""
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import torch

from tta_offline import ROOT, V80, main_list, resolve_entries, spectra_by_panel_key, structure_maps

WORK = ROOT / "analysis/deepseek/work/tta_cell_harness"
CELL = ROOT / "kaggle/p500/tta_cell.py"


def execute(scope):
    exec(compile(CELL.read_text(encoding="utf-8"), str(CELL), "exec"), scope)


def make_fixture(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    split = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
                            columns=["key", "split"])
    panel_keys = set(pd.read_parquet(ROOT / "ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet",
                                    columns=["molecule"]).molecule.astype(str))
    keys = sorted(set(split.loc[split.split.eq("validation"), "key"].astype(str)) & panel_keys)[:10]
    main = pd.read_parquet(ROOT / "ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet",
                           filters=[("scenario", "=", "reference_in_other_libraries"),
                                    ("molecule", "in", keys)])
    query = spectra_by_panel_key(set(keys))
    by_key, pool_by_key, pool_smiles = structure_maps(set(keys))
    groups = {str(mid): frame for mid, frame in main.groupby("molecule", sort=False)}
    submission_rows = []
    evidence_rows = []
    query_parts = []
    for index, mid in enumerate(keys):
        entries = resolve_entries(main_list(groups[mid]).head(25), by_key, pool_by_key, pool_smiles)
        entries = [entry for entry in entries if entry["smiles"]][:5]
        assert len(entries) == 5 and all(entry["smiles"] for entry in entries), mid
        smiles = [entry["smiles"] for entry in entries]
        assert len(set(smiles)) == len(smiles), mid
        sure = index < 8
        submission_rows.append((mid, ";".join(smiles)))
        for rank, entry in enumerate(entries, 1):
            evidence_rows.append((mid, entry["smiles"], rank, True, 0.95 if sure else 0.20))
        query_parts.append(query[mid])
    pd.DataFrame(submission_rows, columns=["molecule_id", "smiles"]).to_csv(path / "submission.csv", index=False)
    pd.DataFrame(evidence_rows, columns=["molecule_id", "smiles", "baseline_rank", "processed", "library_max"]).to_parquet(
        path / "frozen_candidate_evidence.parquet", index=False)
    query_output = pd.concat(query_parts, ignore_index=True).rename(columns={"molecule": "molecule_id"})
    query_output.to_parquet(path / "effective_query_spectra.parquet", index=False)
    return (path / "submission.csv").read_bytes()


def base_scope(path, rerun):
    return {"__name__": "__main__", "ROOT": str(path), "IS_RERUN": rerun,
            "PIPELINE_DONE": True, "NB_T0": time.time(), "OURS_BUNDLE": str(V80)}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # Commit is dry even when every real input and model is available.
    path = WORK / "commit"
    original = make_fixture(path)
    execute(base_scope(path, False))
    audit = json.loads((path / "tta_audit.json").read_text())
    assert audit["status"] == "commit dry run: submission.csv untouched"
    assert (path / "submission.csv").read_bytes() == original
    assert not (path / "submission_pre_tta.csv").exists()

    # Missing required rerun evidence fails closed with the exact original bytes.
    path = WORK / "missing"
    original = make_fixture(path)
    (path / "effective_query_spectra.parquet").unlink()
    execute(base_scope(path, True))
    audit = json.loads((path / "tta_audit.json").read_text())
    assert audit["status"].startswith("fail-closed:")
    assert (path / "submission.csv").read_bytes() == original
    assert (path / "submission.csv").read_bytes() == original

    # A nearly-expired session is also a no-op.
    path = WORK / "late"
    original = make_fixture(path)
    scope = base_scope(path, True)
    scope["NB_T0"] = time.time() - 9 * 3600
    execute(scope)
    assert (path / "submission.csv").read_bytes() == original
    assert json.loads((path / "tta_audit.json").read_text())["status"].startswith("fail-closed: TimeoutError")

    # Real model, 8 pseudo-labels, 3 epochs, 2 re-scored molecules. Swap the current
    # leader on confident rows to prove labels follow frozen rank 1, not the VT leader.
    path = WORK / "applied"
    make_fixture(path)
    current = pd.read_csv(path / "submission.csv", dtype=str, keep_default_na=False)
    for index in range(8):
        values = current.at[index, "smiles"].split(";")
        current.at[index, "smiles"] = ";".join([values[1], values[0]] + values[2:])
    current.to_csv(path / "submission.csv", index=False)
    original = (path / "submission.csv").read_bytes()
    execute(base_scope(path, True))
    audit = json.loads((path / "tta_audit.json").read_text())
    assert audit["status"] == "applied", audit
    assert audit["pseudo_labels"] == 8 and audit["rescored"] == 2
    assert audit["epochs_completed"] == 3 and audit["trainable_parameters"] == 877568
    before = pd.read_csv(path / "submission_pre_tta.csv", dtype=str, keep_default_na=False)
    after = pd.read_csv(path / "submission.csv", dtype=str, keep_default_na=False)
    assert (path / "submission_pre_tta.csv").read_bytes() == original
    assert before.molecule_id.tolist() == after.molecule_id.tolist()
    for index, (old, new) in enumerate(zip(before.smiles, after.smiles)):
        old_list, new_list = old.split(";"), new.split(";")
        assert len(new_list) == len(old_list) and set(new_list) == set(old_list)
        assert len(set(new_list)) == len(new_list) and 1 <= len(new_list) <= 25
        if index < 8:
            assert new == old
    print("[test] commit-dry, missing-input fail-closed, timeout fail-closed, and real applied run: PASS", flush=True)


if __name__ == "__main__":
    main()
