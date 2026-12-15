import pyarrow.parquet as pq
import pandas as pd

for p in [r"data/train.parquet", r"data/test.parquet"]:
    f = pq.ParquetFile(p)
    print("==", p, f.metadata.num_rows, f.metadata.num_columns)
    print(f.schema_arrow)
    print(f.metadata.num_row_groups, "row groups")

t = pd.read_parquet(r"data/test.parquet")
print(t.columns.tolist())
print(t.head(2).to_string()[:1500])

coco = pd.read_pickle(r"ext/prvsiyan__coconut-casmi26-candidates/coco_meta.pkl")
print("coco type", type(coco), len(coco))
print(coco[:2] if isinstance(coco, list) else coco.head(2))
