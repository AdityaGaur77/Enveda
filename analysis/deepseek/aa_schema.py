import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")


def meta(name):
    f = pq.ParquetFile(ROOT / f"data/{name}")
    print("=" * 70)
    print(name, "rows", f.metadata.num_rows, "row_groups", f.num_row_groups)
    print(f.schema_arrow)


meta("train.parquet")
meta("test.parquet")
