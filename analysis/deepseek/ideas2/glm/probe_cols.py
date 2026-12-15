# IDEAS2-glm probe: what columns exist in the competition data?
import pandas as pd, os

root = r"C:\Users\adity\Downloads\Enveda"

tr = pd.read_parquet(os.path.join(root, "data", "train.parquet"))
print("train", tr.shape)
print(list(tr.columns))
print(tr.head(2).to_string())

te = pd.read_parquet(os.path.join(root, "data", "test.parquet"))
print("test", te.shape)
print(list(te.columns))
print(te.head(2).to_string())
