"""Real hidden test graph: data/test.parquet (400 molecules), exact N-1c cell rules.

Writes work/series_hidden_graph.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
_SRC = (WORK / "series_cells" / "c14.py").read_text(encoding="utf-8").split("# ---- notebook entry")[0]
c14 = {}
exec(compile(_SRC, "c14_prefix", "exec"), c14)

df = pd.read_parquet(ROOT / "data/test.parquet")
print("test rows", len(df), "molecules", df.molecule_id.nunique(), "cols", list(df.columns), flush=True)
table = df.copy()
table["_n035_id"] = table["molecule_id"].astype(str)
t0 = time.time()
spec = c14.build_spectra(table, set(table["_n035_id"]))
print("spectra", len(spec), "wall", round(time.time() - t0, 1), flush=True)
g = c14.build_graph(spec)
ids = sorted(spec)
deg = [len(g.get(m, [])) for m in ids]
edges = sum(deg) // 2
print("molecules", len(ids), "with_edge", sum(d > 0 for d in deg), "edges", edges,
      "max_deg", max(deg) if deg else 0, flush=True)
print("degree hist", pd.Series(deg).value_counts().sort_index().to_dict(), flush=True)
out = dict(molecules=len(ids), n_rows=len(df), with_edge=sum(d > 0 for d in deg), edges=edges,
           max_deg=max(deg) if deg else 0, degrees={m: len(g.get(m, [])) for m in ids},
           edge_list=[[a, b, round(float(w), 4)] for a in g for b, w in g[a] if a < b],
           wall_secs=time.time() - t0)
(WORK / "series_hidden_graph.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("saved", WORK / "series_hidden_graph.json", flush=True)
