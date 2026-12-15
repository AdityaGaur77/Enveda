import json
import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = json.loads((W / "big_depth_bench.json").read_text())
df = pd.DataFrame(b["rows"])
print("per-molecule secs:", df.secs.describe().round(1).to_dict())
print("t_fp", df.t_fp.describe().round(1).to_dict())
print("t_model", df.t_model.describe().round(1).to_dict())
print("n_rows", df.n_rows.describe().round(0).to_dict())
print("n_ok", df.n_ok.describe().round(0).to_dict())
