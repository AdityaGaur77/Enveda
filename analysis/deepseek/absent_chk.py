import json
import pathlib

import pandas as pd

W = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
bd = json.loads((W / "big_depth_bench.json").read_text(encoding="utf-8"))
D = pd.DataFrame(bd["rows"])
Dw = pd.read_parquet(W / "big_depth_windows.parquet")
print(D.columns.tolist(), D.shape)
print(Dw.columns.tolist(), Dw.shape, Dw.dtypes.to_dict())
print(D.head(3).to_string())
print("keys overlap:", len(set(D.key.astype(str)) & set(Dw.key.astype(str))))
print(Dw.head(3).to_string())
