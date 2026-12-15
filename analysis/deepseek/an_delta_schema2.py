import pyarrow.parquet as pq
import pyarrow.dataset as ds
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = ROOT / "data/train.parquet"
pf = pq.ParquetFile(p)
print(pf.schema_arrow)
print("rows", pf.metadata.num_rows)
t = pf.read_row_group(0, columns=["inchikey14", "normalized_smiles"]).slice(0, 3)
print(t.to_pydict())
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
print(pop.sanpier_key.head(3).tolist())
