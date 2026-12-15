import pyarrow.parquet as pq
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("big_depth_windows.parquet", "tierens_window_scores.parquet", "big_depth_population.parquet"):
    p = W / name
    f = pq.ParquetFile(p)
    print("==", name, f.metadata.num_rows, "rows")
    print("   cols", f.schema_arrow.names)
