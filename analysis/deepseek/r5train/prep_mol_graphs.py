#!/usr/bin/env python3
"""Pre-extract compact CSR 2D molecular graphs for all molecules in mol_meta.parquet using local CPU."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec2graph_kit as gkit


def _worker(smiles_chunk: list[str]):
    out = []
    for s in smiles_chunk:
        g = gkit.smiles_to_graph(s)
        if g is None:
            out.append((np.zeros((1, 8), dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8)))
        else:
            out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("./scorer_v2_next_data"), help="Directory containing mol_meta.parquet")
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.time()
    mol = pd.read_parquet(args.data / "mol_meta.parquet", columns=["smiles"])
    smiles = mol["smiles"].astype(str).tolist()
    n = len(smiles)
    print(f"[prep-graphs] Extracting 2D graphs for {n:,} molecules on {args.workers} CPU workers...", flush=True)

    chunk_sz = 4096
    chunks = [smiles[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
    atom_ptr = np.zeros(n + 1, dtype=np.int32)
    edge_ptr = np.zeros(n + 1, dtype=np.int32)
    af_parts, es_parts, ed_parts, ef_parts = [], [], [], []
    idx = 0

    with mp.Pool(args.workers) as pool:
        for ci, res in enumerate(pool.imap(_worker, chunks)):
            for af, es, ed, ef in res:
                atom_ptr[idx + 1] = atom_ptr[idx] + af.shape[0]
                edge_ptr[idx + 1] = edge_ptr[idx] + es.shape[0]
                af_parts.append(af)
                if es.size:
                    es_parts.append(es)
                    ed_parts.append(ed)
                    ef_parts.append(ef)
                idx += 1
            if (ci + 1) % 25 == 0 or (ci + 1) == len(chunks):
                print(f"  done {idx:,}/{n:,} ({time.time()-t0:.1f}s), atoms={atom_ptr[idx]:,}, edges={edge_ptr[idx]:,}", flush=True)

    atom_feat = np.concatenate(af_parts, axis=0)
    edge_src = np.concatenate(es_parts, axis=0)
    edge_dst = np.concatenate(ed_parts, axis=0)
    edge_feat = np.concatenate(ef_parts, axis=0)
    out_p = args.data / "mol_graphs_715k.npz"
    np.savez(
        out_p,
        atom_ptr=atom_ptr,
        atom_feat=atom_feat,
        edge_ptr=edge_ptr,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_feat=edge_feat,
    )
    print(
        f"[prep-graphs] DONE in {time.time()-t0:.1f}s -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | "
        f"mean_atoms={atom_ptr[-1]/n:.1f}, mean_dir_edges={edge_ptr[-1]/n:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
