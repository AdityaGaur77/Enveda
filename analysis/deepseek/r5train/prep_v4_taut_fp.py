#!/usr/bin/env python3
"""Prepare 2048-bit tautomer-canonical Morgan R2 packed FPs ([N_mol, 256] uint8) matching v1/v80/x1full's structure invariant."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_R2 = None
_TE = None


def _init():
    global _R2, _TE
    RDLogger.DisableLog("rdApp.*")
    _R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _TE = rdMolStandardize.TautomerEnumerator()
    _TE.SetMaxTautomers(100)
    _TE.SetMaxTransforms(100)


def _worker(items):
    """items: list of (smiles, already_canon: bool) -> uint8[n, 256]."""
    n = len(items)
    out = np.zeros((n, 256), dtype=np.uint8)
    for i, (smi, already) in enumerate(items):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        if not already:
            try:
                m = _TE.Canonicalize(m)
            except Exception:
                pass
        fp = _R2.GetFingerprintAsNumPy(m)
        out[i] = np.packbits(fp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("./scorer_v2_next_data"))
    ap.add_argument(
        "--v80-mols",
        type=pathlib.Path,
        default=None,
        help="Optional molecules.parquet from popwenman/casmi26-scorer-train-v80 to reuse pre-canonicalized train SMILES",
    )
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.time()
    mol = pd.read_parquet(args.data / "mol_meta.parquet", columns=["ik14", "smiles"])
    v80_map = {}
    if args.v80_mols is not None and args.v80_mols.is_file():
        vm = pd.read_parquet(args.v80_mols, columns=["key", "smiles"])
        v80_map = dict(zip(vm["key"].astype(str), vm["smiles"].astype(str)))
        print(f"[prep-v4] Loaded {len(v80_map):,} pre-canonicalized train SMILES from {args.v80_mols}", flush=True)

    items = []
    reused = 0
    for ik, smi in zip(mol["ik14"].astype(str), mol["smiles"].astype(str)):
        c = v80_map.get(ik)
        if c is not None:
            items.append((c, True))
            reused += 1
        else:
            items.append((smi, False))
    print(f"[prep-v4] Reused {reused:,}/{len(items):,} canonical train SMILES; computing 2048-bit taut-canon R2 on {args.workers} CPUs...", flush=True)

    cs = 8000
    chunks = [items[i : i + cs] for i in range(0, len(items), cs)]
    parts = []
    with mp.Pool(args.workers, initializer=_init) as pool:
        for done, arr in enumerate(pool.imap(_worker, chunks, chunksize=1), 1):
            parts.append(arr)
            if done % 15 == 0 or done == len(chunks):
                print(f"  chunk {done}/{len(chunks)} ({time.time()-t0:.1f}s)", flush=True)

    fps = np.vstack(parts)
    out_p = args.data / "mol_fp_v4_taut_r2_packed.npy"
    np.save(out_p, fps)
    print(f"[prep-v4] Saved {out_p} shape={fps.shape} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
