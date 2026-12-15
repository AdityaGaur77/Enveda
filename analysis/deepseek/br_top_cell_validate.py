"""Local dry-run/rerun test for br_top_cell.py; writes only work/br_top_cell_test."""
import json
import runpy
from pathlib import Path

import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
BASE = R / "analysis/deepseek/work/br_top_cell_test"
g = runpy.run_path(str(R / "analysis/deepseek/br_top_cell.py"), run_name="br_top_test")
g["_br_top_h2o_selftest"]()
# The shipped default is disabled after NO-GO; arm it explicitly only inside this local test.
g["_br_top_h2o_run"].__globals__["BR_TOP_H2O_ON"] = True
sub = pd.DataFrame(dict(molecule_id=["a", "b", "c"], smiles=["N;CO;CCC", "CO;C;CCC", "N;CC;CCC"]))
test = pd.DataFrame(dict(molecule_id=["a", "b", "c"], adduct=["[M-H2O+H]+", "[M-2H2O+H]+", "[M+H]+"]))
for rerun in (False, True):
    root = BASE / ("rerun" if rerun else "dry")
    comp = root / "input"
    work = root / "work"
    comp.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    sub.to_csv(work / "submission.csv", index=False)
    test.to_parquet(comp / "test.parquet", index=False)
    g["_br_top_h2o_run"].__globals__["COMP"] = str(comp)
    g["_br_top_h2o_run"].__globals__["IS_RERUN"] = rerun
    audit = g["_br_top_h2o_run"](str(work))
    got = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    if rerun:
        assert list(got.smiles) == ["CO;N;CCC", "CO;C;CCC", "N;CC;CCC"]
        assert audit["status"] == "applied" and audit["changed"] == 1
        assert (work / "submission_pre_br_top_h2o.csv").exists()
    else:
        assert got.equals(sub)
        assert audit["status"] == "dry_run_only"
        assert (work / "br_top_h2o_dryrun.csv").exists()
    assert (work / "br_top_h2o_audit.json").exists()
print(json.dumps(dict(cell_selftest="passed", dry_run="submission unchanged", rerun="one intended swap; multiset preserved"), indent=1))
