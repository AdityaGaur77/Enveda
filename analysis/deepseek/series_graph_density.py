"""Graph density at tau=0.6 with the exact N-1c cell rules (work/series_cells/c14.py).

Sets:
  * big_depth bench: the 100 held-out timsTOF class-3 truths
  * v66 SIM test parquets (work/msgpt/sim{0,1,2}_test.parquet): ~117 molecules each,
    the same size regime as the 400-molecule hidden test set.

Writes analysis/deepseek/work/series_graph.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
_SRC = (WORK / "series_cells" / "c14.py").read_text(encoding="utf-8")
_SRC = _SRC.split("# ---- notebook entry")[0]
c14 = {}
exec(compile(_SRC, "c14_prefix", "exec"), c14)  # definitions only; the notebook-run guard is dropped


def spectra_from_table(df, id_col="molecule_id"):
    table = df.copy()
    table["_n035_id"] = table[id_col].astype(str)
    allowed = set(table["_n035_id"])
    return c14.build_spectra(table, allowed)


def graph_stats(spectra, graph, label):
    ids = sorted(spectra)
    deg = [len(graph.get(m, [])) for m in ids]
    edges = sum(deg) // 2
    with_edge = sum(d > 0 for d in deg)
    print(f"{label}: molecules={len(ids)} with_edge={with_edge} "
          f"({with_edge / max(len(ids), 1):.1%}) edges={edges} "
          f"max_deg={max(deg) if deg else 0} mean_deg={np.mean(deg) if deg else 0:.2f}",
          flush=True)
    comp = sorted((d for d in deg if d > 0), reverse=True)
    print("   degree list:", comp, flush=True)
    return dict(label=label, molecules=len(ids), with_edge=with_edge, edges=edges,
                max_deg=max(deg) if deg else 0,
                mean_deg=float(np.mean(deg)) if deg else 0.0,
                degrees={m: len(graph.get(m, [])) for m in ids})


def main():
    out = {"tau": 0.6, "sets": []}
    t0 = time.time()

    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    spec = spectra_from_table(sp)
    g = c14.build_graph(spec)
    out["sets"].append(graph_stats(spec, g, "big_depth_100"))
    out["big_depth_edges"] = [[a, b, round(float(w), 4)] for a in g for b, w in g[a] if a < b]

    for k in range(3):
        df = pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet")
        spec = spectra_from_table(df)
        g = c14.build_graph(spec)
        out["sets"].append(graph_stats(spec, g, f"sim{k}"))
        out[f"sim{k}_edges"] = [[a, b, round(float(w), 4)] for a in g for b, w in g[a] if a < b]

    out["wall_secs"] = time.time() - t0
    (WORK / "series_graph.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / "series_graph.json", "wall", round(out["wall_secs"], 1), flush=True)


if __name__ == "__main__":
    main()
