"""Score the full +-10 ppm tier window for the 100 big_depth truths and keep the top candidates
with their Murcko / generic scaffolds.

Scoring is big_depth_bench.py's worker (same model, fingerprint transform and window), streamed in
blocks so one worker stays under ~200 MB. One row per distinct stored key (max score over duplicate
rows). Keeps the top KEEP keys by score plus the truth (a key far below the truth cannot be lifted
into the top 5 by a bounded boost; the score at the cut is recorded).

Writes work/series_tier_cands.parquet (incrementally) and work/series_tier_meta.parquet.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import big_depth_bench as bd  # noqa: E402

KEEP = 1500
BLOCK = 512


def _scaffolds(smiles):
    Chem, Murcko = bd._W["Chem"], bd._W["Murcko"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", ""
    try:
        m = Murcko.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = ""
    try:
        base = Murcko.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(Murcko.MakeScaffoldGeneric(base))
    except Exception:
        g = ""
    return m, g


def job(task):
    t0 = time.time()
    key, truth_row, mass, spectra = task
    torch = bd._W["torch"]
    Chem, gen = bd._W["Chem"], bd._W["gen"]
    lo, hi, smis = bd._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    ik = bd._W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]

    cfg = bd._W["cfg"]
    model = bd._W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = bd._W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = bd._W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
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
    with torch.inference_mode():
        for start in range(0, n_rows, BLOCK):
            rows = smis[start:start + BLOCK]
            fpm = np.zeros((len(rows), cfg["fp_bits"]), np.float32)
            valid = []
            for j, s in enumerate(rows):
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                fpm[j] = gen.GetFingerprintAsNumPy(mol)
                valid.append(j)
            if not valid:
                continue
            fp = torch.as_tensor(fpm[valid], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[np.asarray(valid) + start] = s.cpu().numpy()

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
        rows.append(dict(window=key, ckey=k, smiles=smi_of[k], score=best[k], base_rank=rank[k],
                         scaffold_m=sm, scaffold_g=sg, is_truth=int(k == truth_row)))
    tail = float(best[order[KEEP]]) if len(order) > KEEP else float("nan")
    return dict(key=key, truth_row=truth_row, n_rows=n_rows, n_keys=len(order),
                truth_rank=rank.get(truth_row), score_cut=tail, rows=rows,
                secs=time.time() - t0)


def main():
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
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    frames, meta = [], []
    path = WORK / "series_tier_cands.parquet"
    try:
        with Pool(2, initializer=bd._init) as P:
            for i, r in enumerate(P.imap_unordered(job, tasks, chunksize=1), 1):
                if "error" in r:
                    meta.append(dict(key=r["key"], error=r["error"]))
                    continue
                meta.append(dict(key=r["key"], n_rows=r["n_rows"], n_keys=r["n_keys"],
                                 truth_rank=r["truth_rank"], score_cut=r["score_cut"], secs=r["secs"]))
                if r["rows"]:
                    frames.append(pd.DataFrame(r["rows"]))
                if i % 10 == 0 or i == len(tasks):
                    df = pd.concat(frames, ignore_index=True)
                    df.to_parquet(path, index=False)
                    pd.DataFrame(meta).to_parquet(WORK / "series_tier_meta.parquet", index=False)
                    print("done", i, "windows", len(df), "wall", round(time.time() - t0, 1), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    print("final", len(pd.concat(frames)), "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
