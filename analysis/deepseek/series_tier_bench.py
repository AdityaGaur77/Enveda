"""Full +/-10 ppm tier window for big_depth truths, with RDKit scaffolds (memory-lean).

Same scorer/window as big_depth_bench.py. Streaming fingerprint blocks keep per-worker memory low
(the box is shared). Keeps the top --keep distinct keys by model score plus the truth and computes
  scaffold_m = Murcko scaffold SMILES
  scaffold_g = generic Murcko scaffold SMILES
for the kept keys.

  --mids FILE   JSON list of molecule ids to score (default: all with spectra)
  --chunk N     tasks per pool round (results are written per chunk, then concatenated)
"""
from __future__ import annotations

import argparse
import json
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
    _W["torch"] = torch
    _W["Chem"] = Chem
    _W["Murcko"] = MurckoScaffold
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
        g = ""
        if m:
            m2 = Chem.MolFromSmiles(m)
            if m2 is not None:
                g = Chem.MolToSmiles(Murcko.MakeScaffoldGeneric(m2))
    except Exception:
        g = ""
    return m, g


def job(task):
    t0 = time.time()
    key, truth_row, mass, spectra, keep = task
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

    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 512):
            block = smis[start:start + 512]
            fpm = np.zeros((len(block), cfg["fp_bits"]), np.float32)
            okm = np.zeros(len(block), bool)
            for j, s in enumerate(block):
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                fpm[j] = gen.GetFingerprintAsNumPy(mol)
                okm[j] = True
            ix = np.flatnonzero(okm)
            if not len(ix):
                continue
            fp = torch.as_tensor(fpm[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[start + ix] = s.cpu().numpy()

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
    ks = order[:keep]
    if truth_row in rank and truth_row not in ks:
        ks = ks + [truth_row]
    rows = []
    for k in ks:
        m, g = _scaffolds(smi_of[k])
        rows.append(dict(window=key, ckey=k, smiles=smi_of[k], score=best[k], base_rank=rank[k],
                         scaffold_m=m, scaffold_g=g, is_truth=int(k == truth_row)))
    return dict(key=key, n_rows=n_rows, n_keys=len(order), truth_rank=rank.get(truth_row),
                truth_score=float(best[truth_row]) if truth_row in best else None,
                score5=float(best[order[4]]) if len(order) > 4 else None,
                score_tail=float(best[order[keep]]) if len(order) > keep else None,
                rows=rows, secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--mids", default="")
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
    want = set(json.loads(Path(args.mids).read_text())) if args.mids else None
    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)], args.keep)
             for r in pop.itertuples(index=False) if str(r.key) in by and (want is None or str(r.key) in want)]
    print("tasks", len(tasks), "workers", args.workers, "keep", args.keep, flush=True)

    t0 = time.time()
    meta, parts = [], []
    with Pool(args.workers, initializer=_init) as P:
        for start in range(0, len(tasks), args.chunk):
            block = tasks[start:start + args.chunk]
            res = P.map(job, block, chunksize=1)
            frames = []
            for r in res:
                meta.append({k: v for k, v in r.items() if k != "rows"})
                if r.get("rows"):
                    frames.append(pd.DataFrame(r["rows"]))
            if frames:
                f = pd.concat(frames, ignore_index=True)
                p = WORK / f"series_tier_part_{start:03d}.parquet"
                f.to_parquet(p, index=False)
                parts.append(p)
            print("chunk", start, "of", len(tasks), "keys", [r.get("n_keys") for r in res],
                  "wall", round(time.time() - t0, 1), flush=True)
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    df.to_parquet(WORK / "series_tier_candidates.parquet", index=False)
    m = pd.DataFrame(meta)
    m.to_parquet(WORK / "series_tier_meta.parquet", index=False)
    for p in parts:
        p.unlink()
    print(m[["n_rows", "n_keys", "truth_rank", "secs"]].describe().to_string(), flush=True)
    print("cands", len(df), "windows", df.window.nunique(), "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
