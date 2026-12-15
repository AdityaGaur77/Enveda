"""Low-memory full-window scorer for the TASK_SERIES scaffold test.

Same model / window / fingerprint transform as big_depth_bench.py, but fingerprints are streamed in
blocks (no n_rows x 2048 matrix), so one worker fits in a few hundred MB. Per window it keeps the
top KEEP distinct keys by score (plus the truth) with Murcko + generic scaffolds.

Usage:  py -3.14 -X utf8 -u analysis/deepseek/series_tier_lowmem.py --workers 1
Writes  work/series_parts/part_XXX.parquet  (resumable; rerun skips finished parts)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
WORK = ROOT / "analysis/deepseek/work"
PARTS = WORK / "series_parts"
PPM = 10.0
KEEP = 3000
_W = {}


def _init():
    sys.path.insert(0, str(BUNDLE))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    import torch
    from features import metadata, peaks
    from model import SpectrumCandidateModel

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _W.update(torch=torch, Chem=Chem, Murcko=MurckoScaffold,
              gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), peaks=peaks,
              metadata=metadata)
    cfg = json.loads((BUNDLE / "config.json").read_text())
    model = SpectrumCandidateModel(cfg)
    obj = torch.load(BUNDLE / "best_validation_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    _W["cfg"] = cfg
    _W["model"] = model
    _W["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _W["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _W["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    _W["ik"] = np.load(POP / "pc_ik14.npy", mmap_mode="r")


def _window(target):
    mass, off, buf = _W["mass"], _W["off"], _W["buf"]
    tol = target * PPM * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left"))
    hi = int(np.searchsorted(mass, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def _scaffolds(smiles):
    Chem, Murcko = _W["Chem"], _W["Murcko"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", ""
    try:
        m = Murcko.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = ""
    try:
        b = Murcko.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(Murcko.MakeScaffoldGeneric(b))
    except Exception:
        g = ""
    return m, g


def job(task):
    t0 = time.time()
    key, truth_row, mass, spectra = task
    torch = _W["torch"]
    Chem, gen = _W["Chem"], _W["gen"]
    lo, hi, smis = _window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    ik = _W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]

    cfg, model = _W["cfg"], _W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = _W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = _W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
                              s.get("collision_energy"))
        p_records.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(p_records), 64):
            b = p_records[start:start + 64]
            t = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            z, p = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(z)
            ps.append(p)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)

    scores = np.full(n_rows, -np.inf, np.float64)
    BLOCK = 512
    with torch.inference_mode():
        for start in range(0, n_rows, BLOCK):
            block = smis[start:start + BLOCK]
            fps, ok = [], []
            for s in block:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                fps.append(gen.GetFingerprintAsNumPy(mol))
                ok.append(True)
            if not ok:
                continue
            fp = torch.as_tensor(np.array(fps), dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            ix = np.flatnonzero(ok) + start
            scores[ix] = s.cpu().numpy()
            del fp, s, fps

    best, smi_of = {}, {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if not np.isfinite(v):
            continue
        if k not in best or v > best[k]:
            best[k] = v
            smi_of[k] = smis[i]
    order = sorted(best, key=lambda k: (-best[k], k))
    rank = {k: r for r, k in enumerate(order, 1)}
    keep = order[:KEEP]
    if truth_row in rank and truth_row not in keep:
        keep.append(truth_row)
    rows = []
    for k in keep:
        sm, sg = _scaffolds(smi_of[k])
        rows.append(dict(ckey=k, smiles=smi_of[k], score=best[k], base_rank=rank[k],
                         scaffold_m=sm, scaffold_g=sg, is_truth=int(k == truth_row)))
    return dict(key=key, truth_row=truth_row, n_rows=n_rows, n_keys=len(order),
                truth_rank=rank.get(truth_row),
                score_tail=float(best[order[KEEP]]) if len(order) > KEEP else None,
                rows=rows, secs=time.time() - t0)


def build_tasks():
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[cols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    return [(str(r.key), str(r.key), float(r.mass), by[str(r.key)])
            for r in pop.itertuples(index=False) if str(r.key) in by]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    PARTS.mkdir(exist_ok=True)
    tasks = build_tasks()
    if args.limit:
        tasks = tasks[:args.limit]
    done = {int(p.stem.split("_")[1]) for p in PARTS.glob("part_*.parquet")}
    todo = [(i, t) for i, t in enumerate(tasks) if i not in done]
    print(f"tasks {len(tasks)} done {len(done)} todo {len(todo)} workers {args.workers}", flush=True)
    t0 = time.time()
    for b0 in range(0, len(todo), args.batch):
        batch = todo[b0:b0 + args.batch]
        try:
            with Pool(args.workers, initializer=_init) as P:
                res = P.map(job, [t for _, t in batch], chunksize=1)
        except Exception:
            traceback.print_exc()
            raise
        for (i, _), r in zip(batch, res):
            if "cand" in r:
                continue
            f = pd.DataFrame(r["rows"]).assign(window=r["key"])
            f.to_parquet(PARTS / f"part_{i:03d}.parquet", index=False)
            meta = {k: v for k, v in r.items() if k != "rows"}
            (PARTS / f"meta_{i:03d}.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"batch {b0 // args.batch} done, wall {round(time.time() - t0, 1)} s", flush=True)
    print("ALL DONE wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
