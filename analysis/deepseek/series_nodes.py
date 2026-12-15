import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
g = json.loads((W / "series_graph.json").read_text())
edges = g["big_depth_edges"]
nodes = sorted({a for a, b, w in edges} | {b for a, b, w in edges})

b = pd.DataFrame(json.loads((W / "big_depth_bench.json").read_text())["rows"])
b["key"] = b.key.astype(str)
s = b[b.key.isin(nodes)].set_index("key").reindex(nodes)
print(len(nodes), "graph nodes")
print(s[["n_rows", "rank_model", "rank_blend", "rank_pop"]].to_string())
for col in ("rank_model", "rank_blend"):
    r = s[col].astype(float)
    print(col, "top1", int((r <= 1).sum()), "top5", int((r <= 5).sum()), "top25", int((r <= 25).sum()),
          "median", r.median())
print("credit5 sum", round(float(((s.rank_model <= 5) / (2 * s.rank_model)).sum()), 4))
