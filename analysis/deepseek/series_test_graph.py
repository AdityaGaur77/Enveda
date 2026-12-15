"""Graph density on the real hidden test set (data/test.parquet, 400 molecules),
with the N-1c cell-14 spectrum representation and edge rule (modified cosine >= 0.6,
>= 6 matched peaks, best over shared adducts). Writes work/series_test_graph.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
_SRC = (WORK / "series_cells" / "c14.py").read_text(encoding="utf-8").split("# ---- notebook entry")[0]
c14 = {}
exec(compile(_SRC, "c14_prefix", "exec"), c14)


def main():
    t0 = time.time()
    test = pd.read_parquet(ROOT / "data/test.parquet")
    print("test rows", len(test), "molecules", test.molecule_id.nunique(), flush=True)
    table = test.copy()
    table["_n035_id"] = table["molecule_id"].astype(str)
    allowed = set(table["_n035_id"])
    spectra = c14["build_spectra"](table, allowed)
    print("spectra built", len(spectra), "wall", round(time.time() - t0, 1), flush=True)
    graph = c14["build_graph"](spectra)
    ids = sorted(spectra)
    deg = {m: len(graph.get(m, [])) for m in ids}
    edges = [[a, b, round(float(w), 4)] for a in graph for b, w in graph[a] if a < b]
    # connected components
    seen, comps = set(), []
    for m in ids:
        if m in seen:
            continue
        stack, comp = [m], []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(n for n, _ in graph.get(x, []))
        comps.append(sorted(comp))
    comps.sort(key=len, reverse=True)
    out = dict(molecules=len(ids), with_edge=sum(d > 0 for d in deg.values()), edges=len(edges),
               max_deg=max(deg.values()) if deg else 0,
               mean_deg=float(np.mean(list(deg.values()))) if deg else 0.0,
               n_components_ge2=sum(len(c) >= 2 for c in comps),
               largest_components=[len(c) for c in comps[:10]],
               degrees=deg, edge_list=edges, wall_secs=time.time() - t0)
    (WORK / "series_test_graph.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print({k: out[k] for k in ("molecules", "with_edge", "edges", "max_deg", "n_components_ge2",
                               "largest_components", "wall_secs")}, flush=True)


if __name__ == "__main__":
    main()
