"""TASK_AN_MAIN prep: leak-free library neighbours + test-test graph on the v66 SIM shards.

Instrument: work/out_v66-sim{0,1,2} are real 0.51x pipeline shards (SIM_DETRAIN=1) whose *test spectra*
exist in work/msgpt/sim{k}_test.parquet. Shards 3-5 have no spectra -> the N-1c cell and the analogue
channel are no-ops there, so the measurement is confined to shards 0-2 (348 molecules).

Library: the shipped consensus library from data/train.parquet (train_full.npz, built by an_lib_build.py
with the notebook's own `load_library`, [M+H]+/[M-H]-, 8 rows/group, top-120 bins, sqrt+L2).
Leak rule: every simulated test molecule's own InChIKey-14 is in train.parquet (694/694), so the whole
shard's truth-key set is excluded from every query's neighbour search -- the hidden test is absent from the
library, and this reproduces that. (Excluding only the query's own key would leave 116 other test
molecules' spectra in the library, which the real run never has.)

Outputs: analysis/deepseek/work/anmain/sim{k}_prep.json
    graph:      mid -> [[neighbour, cosine], ...]      (build_graph, tau 0.6, >=6 matches)
    deltas:     "a|b" -> [delta, prec_a, prec_b]        (edge_deltas)
    lib_edges:  mid -> [[ik, cosine, delta, qprec, lprec], ...]  (select_library_edges k=5, exclusion)
    structures: ik -> smiles                             (train_full_struct, only the used keys)
    truth:      mid -> truth inchiKey14 (sim_truth.csv)

Run: py -3.14 -X utf8 analysis/deepseek/an_main_prep.py [--shards 0,1,2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SIM = ROOT / "work"
WORK = ROOT / "analysis/deepseek/work"
OUT = WORK / "anmain"
LIBDIR = WORK / "anlib"
CELL = WORK / "series_cells" / "c14.py"
ADDUCTS = ("[M+H]+", "[M-H]-")
CHUNK = 100_000


def cell_ns():
    src = CELL.read_text(encoding="utf-8")
    head = src.split("# ---- notebook entry")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<c14>", "exec"), ns)
    ns["_NNET_MIN_FREE_GB"] = 0.05
    return ns


def load_library():
    z = np.load(LIBDIR / "train_full.npz")
    lib = {ad: dict(ptr=z[ad + "|ptr"], bins=z[ad + "|bins"], amp=z[ad + "|amp"],
                    prec=z[ad + "|prec"], ik=z[ad + "|ik"]) for ad in ADDUCTS}
    return lib


def slice_lib(lib, lo, hi):
    """Slice each adduct by the same entry-index window; short adducts yield an empty part (skipped by the caller)."""
    out = {}
    for ad in ADDUCTS:
        L = lib[ad]
        n = len(L["prec"])
        a, b = min(lo, n), min(hi, n)
        if b <= a:
            out[ad] = dict(ptr=np.zeros(1, np.int64), bins=np.zeros(0, np.int64), amp=np.zeros(0),
                           prec=np.zeros(0), ik=np.zeros(0, dtype="U14"))
            continue
        start, stop = int(L["ptr"][a]), int(L["ptr"][b])
        sizes = np.diff(L["ptr"][a:b + 1])
        out[ad] = dict(ptr=np.concatenate([[0], np.cumsum(sizes)]), bins=L["bins"][start:stop],
                       amp=L["amp"][start:stop], prec=L["prec"][a:b], ik=L["ik"][a:b])
    return out


def chunked_raw_edges(ns, spectra, lib, log):
    """library_raw_edges over library slices; union of per-slice top-100 is a superset of the global top-100."""
    n = max(len(lib[ad]["prec"]) for ad in ADDUCTS)
    raw = []
    t0 = time.time()
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        part = slice_lib(lib, lo, hi)
        got = ns["library_raw_edges"](spectra, part)
        raw.extend(got)
        log(f"    chunk {lo}-{hi}: raw {len(got)}  total {len(raw)}  {time.time() - t0:.0f}s")
        del part
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0,1,2")
    a = ap.parse_args()
    shards = [int(x) for x in a.shards.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)

    t_all = time.time()

    def log(msg):
        print(msg, flush=True)

    ns = cell_ns()
    log("cell loaded")
    lib = load_library()
    log("library loaded: " + str({ad: int(len(lib[ad]["prec"])) for ad in ADDUCTS}))

    struct = pd.read_parquet(LIBDIR / "train_full_struct.parquet")
    S = dict(zip(struct.ik.astype(str), struct.smiles.astype(str)))
    del struct

    truth_all = pd.concat([pd.read_csv(SIM / f"out_v66-sim{k}" / "sim_truth.csv") for k in range(6)],
                          ignore_index=True)
    truth_all["mid"] = truth_all.mid.astype(str)
    truth_all["ik"] = truth_all.ik.astype(str)

    for k in shards:
        t0 = time.time()
        rows = pd.read_parquet(SIM / f"out_v66-sim{k}" / "rank_rows.parquet")
        mids = sorted(rows.mid.astype(str).unique())
        sp = pd.read_parquet(SIM / "msgpt" / f"sim{k}_test.parquet")
        sp = sp[sp.molecule_id.astype(str).isin(mids)].copy()
        spectra = ns["build_spectra"](sp, set(mids))
        log(f"shard {k}: molecules {len(mids)}  with spectra {len(spectra)}")

        graph = ns["build_graph"](spectra)
        deltas = ns["edge_deltas"](spectra, graph) if graph else {}
        log(f"  graph: {len(graph)} nodes  {sum(len(v) for v in graph.values()) // 2} edges"
            f"  {time.time() - t0:.0f}s")

        t_truth = truth_all[truth_all.shard == k]
        truth = dict(zip(t_truth.mid.astype(str), t_truth.ik.astype(str)))
        exclude = set(truth.values()) | {str(x) for x in t_truth.key.astype(str)}
        log(f"  truth keys {len(truth)}  |exclude| {len(exclude)}")

        raw = chunked_raw_edges(ns, spectra, lib, log)
        edges = ns["select_library_edges"](raw, k=5, exclude=exclude)
        log(f"  lib edges: {len(edges)} queries  {sum(len(v) for v in edges.values())} edges"
            f"  {time.time() - t0:.0f}s")
        del raw

        used = sorted({ik for v in edges.values() for ik, *_ in v})
        structs = {ik: S[ik] for ik in used if ik in S}
        missing = [ik for ik in used if ik not in S]
        if missing:
            log(f"  WARNING structures missing for {len(missing)} keys, e.g. {missing[:3]}")

        payload = dict(
            shard=k,
            mids=mids,
            graph={str(m): [[str(nb), float(c)] for nb, c in v] for m, v in graph.items()},
            deltas={f"{lo}|{hi}": [float(d), float(pa), float(pb)] for (lo, hi), (d, pa, pb) in deltas.items()},
            lib_edges={str(m): [[str(ik), float(c), float(d), float(qp), float(lp)] for ik, c, d, qp, lp in v]
                       for m, v in edges.items()},
            structures=structs,
            truth=truth,
        )
        path = OUT / f"sim{k}_prep.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        log(f"  wrote {path}  {path.stat().st_size} bytes  wall {time.time() - t0:.0f}s")

    log(f"done {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
