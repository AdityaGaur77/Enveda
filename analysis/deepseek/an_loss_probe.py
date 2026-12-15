"""Probe data schemas for the an_loss task."""
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in [
    "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
    "data/train.parquet",
    "analysis/deepseek/work/analog_var_neighbors_2ad.parquet",
    "analysis/deepseek/work/big_depth_population.parquet",
    "analysis/deepseek/work/big_depth_tims_spectra.parquet",
]:
    f = pq.ParquetFile(ROOT / p)
    print(p, f.metadata.num_rows)
    print("  ", f.schema_arrow.names)
