"""Read-only environment and schema checks for AN-ORIGIN."""
from pathlib import Path
import importlib.util
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
print("python", sys.version)
print("modules", {x: bool(importlib.util.find_spec(x)) for x in
      ["rdkit", "numpy", "pandas", "pyarrow", "numba", "sklearn", "fpsim2", "chemfp", "faiss", "scipy", "datasketch"]})
from rdkit import rdBase
print("rdkit", rdBase.rdkitVersion)
for path in [ROOT / "data/train.parquet", ROOT / "data/enveda-180-filtered.parquet"]:
    f = pq.ParquetFile(path)
    print(path, "rows", f.metadata.num_rows, "groups", f.metadata.num_row_groups)
    print(f.schema_arrow)
for path in [ROOT / "analysis/deepseek/work/big_depth_population.parquet",
             ROOT / "analysis/deepseek/work/analog_var_neighbors_2ad.parquet"]:
    df = pd.read_parquet(path)
    print(path, df.shape, df.columns.tolist())
    print(df.head(3).to_string())
