"""Rank the full PubChem +/-10 ppm window with a held-out spectrum scorer.

Population: 100 timsTOF class-3 truths in sanpier's validation split (all of them, not a
sample). Truth identity is the competition raw InChIKey14; PubChem's stored key is used
to deduplicate rows. Candidate fingerprints are computed from PubChem SMILES with the
same stereo-strip + tautomer-canonicalized Morgan(2, 2048) transform used by the scorer.

Scores per distinct PubChem key (max over duplicate rows):
  pop    = pc_lsid + pc_lpmid (the frozen notebook's raw popularity prior)
  model  = sanpier best_validation_model.pt spectrum-candidate score
  blend  = zscore(model over window) + 0.15 * pop (frozen v17 lambda)

Usage:
  py -3.11 -I -X utf8 analysis/deepseek/big_depth_bench.py --limit 2 --workers 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
WORK = ROOT / "analysis/deepseek/work"
PPM = 10.0
POP_LAM = 0.15
_W = {}


def _init():
    sys.path.insert(0, str(BUNDLE))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    import torch
    from features import metadata, peaks
    from model import SpectrumCandidateModel

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _W["torch"] = torch
    _W["Chem"] = Chem
    _W["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _W["peaks"] = peaks
    _W["metadata"] = metadata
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
    _W["ls"] = np.load(POP / "pc_lsid.npy", mmap_mode="r")
    _W["lp"] = np.load(POP / "pc_lpmid.npy", mmap_mode="r")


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


def _rank(scores, truth_row, keys):
    """max score per distinct raw PubChem key; return truth rank and max-score row."""
    best = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if k not in best or v > best[k][0]:
            best[k] = (v, i)
    order = sorted(best, key=lambda k: (-best[k][0], k))
    for r, k in enumerate(order, 1):
        if k == truth_row:
            return r, len(order)
    return None, len(order)


def job(task):
    t0 = time.time()
    key, truth_row, mass, spectra = task
    torch = _W["torch"]
    Chem, gen = _W["Chem"], _W["gen"]
    lo, hi, smis = _window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window", secs=time.time() - t0)
    ik = _W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    pop = np.asarray(_W["ls"][lo:hi], np.float64) + np.asarray(_W["lp"][lo:hi], np.float64)

    cfg = _W["cfg"]
    model = _W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = _W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = _W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""), s.get("collision_energy"))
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

    E = np.zeros((n_rows, cfg["fp_bits"]), np.float32)
    ok = np.zeros(n_rows, bool)
    t_prep = time.time()
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    t_fp = time.time() - t_prep

    scores = np.full(n_rows, -np.inf, np.float64)
    t_inf = time.time()
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = s.cpu().numpy()
    t_model = time.time() - t_inf

    if truth_row not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows, secs=time.time() - t0)
    rank_pop, n_unique = _rank(pop, truth_row, keys)
    rank_model, _ = _rank(scores, truth_row, keys)
    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    blend = np.where(finite, (scores - mu) / (sd + 1e-9) + POP_LAM * pop, -np.inf)
    rank_blend, _ = _rank(blend, truth_row, keys)
    return dict(key=key, truth_row=truth_row, n_rows=n_rows, n_unique=n_unique,
                rank_pop=rank_pop, rank_model=rank_model, rank_blend=rank_blend,
                n_ok=int(ok.sum()), secs=time.time() - t0, t_fp=round(t_fp, 3),
                t_model=round(t_model, 3), pop=float(pop[np.where(np.asarray(keys) == truth_row)[0][0]]))


def metrics(df):
    out = {}
    for col in ("rank_pop", "rank_model", "rank_blend"):
        r = df[col].astype(float)
        out[col] = dict(
            n=int(r.notna().sum()),
            top1=float((r <= 1).mean()),
            top25=float((r <= 25).mean()),
            top60=float((r <= 60).mean()),
            top200=float((r <= 200).mean()),
            top500=float((r <= 500).mean()),
            mrr25=float((1 / r.where(r <= 25)).fillna(0).mean()),
            mrr_all=float((1 / r).fillna(0).mean()),
            median_rank=float(r.median()),
            p90_rank=float(r.quantile(0.9)),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="big_depth_bench.json")
    args = ap.parse_args()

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
    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)])
             for r in pop.itertuples(index=False) if str(r.key) in by]
    rng = np.random.default_rng(0)
    if args.limit and args.limit < len(tasks):
        ix = rng.choice(len(tasks), args.limit, replace=False)
        tasks = [tasks[i] for i in ix]
    print("tasks", len(tasks), "workers", args.workers, flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    sec = time.time() - t0
    print(df[["n_rows", "n_unique", "rank_pop", "rank_model", "rank_blend", "secs"]].describe().to_string())
    out = dict(n_tasks=len(df), wall_secs=sec, workers=args.workers,
               metrics=metrics(df), rows=df.to_dict("records"))
    (WORK / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["metrics"], indent=2))
    print("wall", round(sec, 1), "saved", WORK / args.out)


if __name__ == "__main__":
    main()
