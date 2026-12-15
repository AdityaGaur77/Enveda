"""Validate BR_TOP query provenance and the frozen swap arithmetic."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from br_top_h2o_evaluate import evaluate_one

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
q = pd.read_parquet(W / "br_top_h2o_queries.parquet")
sp = pd.read_parquet(W / "br_top_h2o_spectra.parquet")
man = pd.read_parquet(R / "ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet",
                      columns=["key", "split"])
split = dict(zip(man.key.astype(str), man.split.astype(str)))
keys = set(q.key.astype(str))
assert len(q) == len(keys) == 218, (len(q), len(keys))
assert all(split.get(k) == "validation" for k in keys), {split.get(k) for k in keys}
example = pq.read_table(R / "data/train.parquet", columns=["inchikey14"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
example_keys = set(example.inchikey14.astype(str))
assert not (keys & example_keys), sorted(keys & example_keys)
assert not q.ingest_libs.str.contains("enveda-np-examples", regex=False).any()
assert set(sp.key.astype(str)) == keys
assert sp.mass_ppm.max() <= 25.0
water = {"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"}
assert all(any(a in water for a in str(x).split(";")) for x in q.adduct)
assert all(sp[sp.key == k].adduct.isin(water).any() for k in keys)

# Rescue, break, abstention, and tied-score invariance.
br, ar, fire, bp, ap, _ = evaluate_one(np.array([3.0, 2.0, 1.0]), np.array([0, 1, 0]), 1)
assert fire and bp == 2 and ap == 1 and br == 0.5 and ar == 1.0
br, ar, fire, bp, ap, _ = evaluate_one(np.array([3.0, 2.0, 1.0]), np.array([0, 1, 0]), 0)
assert fire and bp == 1 and ap == 2 and br == 1.0 and ar == 0.5
br, ar, fire, bp, ap, _ = evaluate_one(np.array([3.0, 2.0, 1.0]), np.array([1, 1, 0]), 1)
assert not fire and br == ar
br, ar, fire, bp, ap, _ = evaluate_one(np.array([2.0, 2.0, 1.0]), np.array([0, 1, 0]), 0)
assert fire and br == ar == 0.75, (br, ar)

sel_path = W / "br_top_h2o_selection.json"
sel = json.load(open(sel_path))
sel["split"] = "sanpier validation only; every molecule appearing in enveda-np-examples excluded; TOF instruments only"
sel["molecule_level_example_check"] = "passed: zero query keys occur in enveda-np-examples"
sel["swap_unit_tests"] = "passed: rescue, break, abstain, tie-invariance"
sel["mass_ppm_max"] = float(sp.mass_ppm.max())
json.dump(sel, open(sel_path, "w"), indent=1)
print(json.dumps(dict(queries=len(q), spectra=len(sp), split="validation only",
                      example_overlap=len(keys & example_keys), max_mass_ppm=float(sp.mass_ppm.max()),
                      swap_unit_tests="passed"), indent=1))
