import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
pf = pq.ParquetFile(ROOT / "data/train.parquet")
print(pf.schema_arrow.names)
print("rows", pf.metadata.num_rows)
