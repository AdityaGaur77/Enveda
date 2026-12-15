"""Read-only schema and notebook-output reconnaissance for the TTA task."""
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark"

for name in ("panel.parquet", "main_candidates.parquet", "pubchem_candidates.parquet"):
    path = PANEL / name
    parquet = pq.ParquetFile(path)
    print(f"\n=== {name}: {parquet.metadata.num_rows:,} rows ===")
    print(parquet.schema_arrow)
    columns = parquet.schema_arrow.names
    useful = [c for c in ("molecule", "molecule_id", "key", "scorer_key", "connectivity", "smiles",
                          "scenario", "library_max", "is_truth", "rank", "score", "rank_score",
                          "n_spectra", "n_other_lib_spectra", "target", "true_mass") if c in columns]
    print(pd.read_parquet(path, columns=useful).head(4).to_string(index=False))

main = pd.read_parquet(PANEL / "main_candidates.parquet")
print("\n=== Main-candidate scenarios and library-sure counts ===")
for scenario, frame in main.groupby("scenario", observed=True):
    per_molecule = frame.groupby("molecule", observed=True).agg(lib_max=("lib_max", "max"), n=("rank", "size"))
    sure = per_molecule.lib_max >= 0.9
    truth = frame[frame.is_truth].groupby("molecule", observed=True)["rank"].min()
    print(scenario, "molecules", len(per_molecule), "sure", int(sure.sum()), "rest", int((~sure).sum()),
          "lib_max quantiles", per_molecule.lib_max.quantile([0, .1, .25, .5, .75, .9, 1]).round(4).to_dict(),
          "truth-present", int(truth.notna().sum()))
    print("  pool_row<0", int((frame.pool_row < 0).sum()), "rank-1 correct by scenario",
          float(frame[(frame["rank"] == 1)].is_truth.mean()))
print("candidate_key examples", main.candidate_key.dropna().head().tolist())

split = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet", columns=["key", "split"])
panel_keys = set(pd.read_parquet(PANEL / "panel.parquet", columns=["molecule"]).molecule.astype(str))
print("\n=== Panel membership in sanpier molecular split ===")
print(split[split.key.astype(str).isin(panel_keys)].split.value_counts().to_dict(),
      "matched", split.key.astype(str).isin(panel_keys).sum(), "of", len(panel_keys))
validation = set(split.loc[split.split.eq("validation") & split.key.astype(str).isin(panel_keys), "key"].astype(str))
lib = main[main.scenario.eq("reference_in_other_libraries")]
lib_by_molecule = lib.groupby("molecule", observed=True).lib_max.max()
print("clean validation library-sure/rest", sorted((m, round(float(lib_by_molecule[m]), 4)) for m in validation),
      "counts", int((lib_by_molecule.loc[list(validation)] >= .9).sum()), int((lib_by_molecule.loc[list(validation)] < .9).sum()))

for name in ("pool_meta.parquet", "train_structs.parquet"):
    print("\n=== Pool schema", name, "===")
    print(pq.ParquetFile(ROOT / "ext/ahmedberatozer__casmi26-v2-pool" / name).schema_arrow)

nb = json.loads((ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb").read_text(encoding="utf-8"))
print("\n=== Stored notebook output timing lines ===")
pattern = re.compile(r"done in|Pipeline time|elapsed|session |overlay budget|VT OVERLAY|logits for|virtual tier|neural rerank|NEURAL FEATURES|stage", re.I)
for index, cell in enumerate(nb["cells"]):
    texts = []
    for output in cell.get("outputs", []):
        if "text" in output:
            value = output["text"]
            texts.append("".join(value) if isinstance(value, list) else value)
        data = output.get("data", {})
        if "text/plain" in data:
            value = data["text/plain"]
            texts.append("".join(value) if isinstance(value, list) else value)
    for line in "\n".join(texts).splitlines():
        if pattern.search(line):
            print(f"cell {index}: {line[:500]}")
