"""Rebuild the missing v62 simulation query panels from saved shard truths."""
from __future__ import annotations

import hashlib
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/train.parquet"
OUT = ROOT / "analysis/outside/rebuilt_queries"
ADDUCTS = {
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"
}


def truth_table() -> pd.DataFrame:
    parts = [pd.read_csv(ROOT / f"work/out_v65-sim{k}/sim_truth.csv") for k in range(6)]
    sim = pd.concat(parts, ignore_index=True).sort_values("shard", kind="stable")
    # The six files are disjoint shards of one fixed SIM_SET.
    assert sim.mid.is_unique and sim.ik.is_unique and len(sim) == 694
    return sim


def rebuild() -> None:
    sim = truth_table()
    src_of = dict(zip(sim.ik, sim.src))
    keys = set(sim.ik)
    meta_cols = ["inchikey14", "ingest_lib", "adduct", "num_peaks"]
    meta = pq.read_table(TRAIN, columns=meta_cols).to_pandas()
    meta["row"] = np.arange(len(meta), dtype=np.int64)
    c = meta[meta.inchikey14.isin(keys) & meta.adduct.isin(ADDUCTS) & (meta.num_peaks >= 3)].copy()
    src = c.inchikey14.map(src_of)
    c = c[np.where(src == "np", c.ingest_lib == "enveda-np-examples",
                   np.where(src == "e180", c.ingest_lib == "enveda-180",
                            ~c.ingest_lib.str.startswith("enveda")))]
    c = c.sample(frac=1.0, random_state=0)
    c = pd.concat([c.drop_duplicates(["inchikey14", "adduct"]), c]).drop_duplicates("row")
    c = c.groupby("inchikey14", sort=False).head(6)
    qrows = set(c.row.astype(np.int64))
    cls1 = sim.loc[sim.cls1.astype(bool), "ik"]
    hide = keys - set(cls1)
    drop = meta.inchikey14.isin(hide).to_numpy() | meta.row.isin(qrows).to_numpy()

    # Read the selected train rows once.  The same qrow selection is used by
    # every shard; only the molecule-id mapping differs.
    wanted = set(sim.ik)
    row_to_ik = dict(zip(sim.ik, sim.mid))
    query_parts: list[pd.DataFrame] = []
    pf = pq.ParquetFile(TRAIN)
    off = 0
    for batch in pf.iter_batches(batch_size=100_000):
        n = batch.num_rows
        ix = np.arange(off, off + n, dtype=np.int64)
        take = np.isin(ix, np.fromiter(qrows, dtype=np.int64))
        if take.any():
            d = pa.Table.from_batches([batch]).filter(pa.array(take)).to_pandas()
            d["row"] = ix[take]
            query_parts.append(d)
        off += n
    q = pd.concat(query_parts, ignore_index=True)
    q = q[q.inchikey14.isin(wanted)].copy()
    q["molecule_id"] = q.inchikey14.map(row_to_ik)
    q["spectrum_id"] = [f"s_sim{int(r):07d}" for r in q.row]
    cols = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
            "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_orig", "collision_energy_ev",
            "collision_energy_orig_units"]
    q = q.sort_values(["molecule_id", "spectrum_id"], kind="stable")[cols].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for shard in range(6):
        path = OUT / f"sim{shard}_test.parquet"
        q[q.molecule_id.isin(set(sim.loc[sim.shard == shard, "mid"]))].reset_index(drop=True).to_parquet(path)
    print({"truth_molecules": int(len(sim)), "query_rows": int(len(q)),
           "query_molecules": int(q.molecule_id.nunique()), "output": str(OUT)})


if __name__ == "__main__":
    rebuild()
