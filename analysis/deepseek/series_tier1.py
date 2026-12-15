"""Tier scoring for TASK_SERIES, single process, resumable.

Scores the +/-10 ppm window of every big_depth molecule that is incident to an N-1c modified-cosine
edge (33 of 100). Same model, window and fingerprint transform as big_depth_bench.py; fingerprints
streamed in blocks of 512 so the process stays small. For each kept key it stores the model score,
the base rank, and the Murcko / generic scaffold.

Writes one parquet per window: work/series_t1/w_<key>.parquet  (rerun skips finished windows)
      and work/series_t1_meta.parquet once all are done.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
WORK = ROOT / "analysis/deepseek/work"
OUT = WORK / "series_t1"
PPM = 10.0
KEEP = 2000

sys.path.insert(0, str(BUNDLE))
from rdkit import Chem, RDLogger                      # noqa: E402
from rdkit.Chem import rdFingerprintGenerator         # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold       # noqa: E402
import torch                                          # noqa: E402
from features import metadata, peaks                  # noqa: E402
from model import SpectrumCandidateModel              # noqa: E402

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(1)
CFG = json.loads((BUNDLE / "config.json").read_text())
MODEL = SpectrumCandidateModel(CFG)
MODEL.load_state_dict(torch.load(BUNDLE / "best_validation_model.pt", map_location="cpu",
                                 weights_only=True)["state_dict"])
MODEL.eval()
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
MASS = np.load(PC / "pc_mass.npy", mmap_mode="r")
OFF = np.load(PC / "pc_off.npy", mmap_mode="r")
BUF = np.load(PC / "pc_smiles.npy", mmap_mode="r")
IK = np.load(POP / "pc_ik14.npy", mmap_mode="r")


def window(target):
    tol = target * PPM * 1e-6
    lo = int(np.searchsorted(MASS, target - tol, "left"))
    hi = int(np.searchsorted(MASS, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(OFF[lo:hi + 1], np.int64)
    raw = bytes(BUF[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def scaffolds(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return "", ""
    try:
        m = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = ""
    try:
        b = MurckoScaffold.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(b))
    except Exception:
        g = ""
    return m, g


def score_window(key, mass, spectra):
    lo, hi, smis = window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return None, dict(key=key, error="empty window")
    keys = [IK[lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    recs = []
    for s in spectra[:3]:
        p, n = peaks(s["mzs"], s["intensities"], s["precursor_mz"], CFG["max_peaks"])
        m, a = metadata(s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
                        s.get("collision_energy"))
        recs.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(recs), 64):
            b = recs[start:start + 64]
            t = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            z, p = MODEL.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(z)
            ps.append(p)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)
    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 512):
            block = smis[start:start + 512]
            fpm = np.zeros((len(block), CFG["fp_bits"]), np.float32)
            ok = np.zeros(len(block), bool)
            for j, s in enumerate(block):
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                fpm[j] = GEN.GetFingerprintAsNumPy(mol)
                ok[j] = True
            ix = np.flatnonzero(ok)
            if not len(ix):
                continue
            fp = torch.as_tensor(fpm[ix], dtype=torch.float32)
            v = (MODEL.encode_molecules(fp) @ zq) / CFG["temperature"]
            v = v + CFG["fp_score_weight"] * (fp @ pq) / CFG["fp_bits"]
            scores[start + ix] = v.cpu().numpy()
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
    ks = order[:KEEP]
    if key in rank and key not in ks:
        ks = ks + [key]
    sm, sg = {}, {}
    for k in ks:
        a, b = scaffolds(smi_of[k])
        sm[k], sg[k] = a, b
    df = pd.DataFrame(dict(ckey=ks, smiles=[smi_of[k] for k in ks],
                           score=[best[k] for k in ks], base_rank=[rank[k] for k in ks],
                           scaffold_m=[sm[k] for k in ks], scaffold_g=[sg[k] for k in ks],
                           is_truth=[int(k == key) for k in ks]))
    meta = dict(key=key, n_rows=n_rows, n_keys=len(order),
                truth_rank=rank.get(key),
                score1=float(best[order[0]]),
                score5=float(best[order[4]]) if len(order) > 4 else None,
                score_cut=float(best[order[KEEP - 1]]) if len(order) >= KEEP else None,
                kept=len(ks))
    return df, meta


def main():
    OUT.mkdir(exist_ok=True)
    graph = json.loads((WORK / "series_graph.json").read_text())
    nodes = sorted({a for a, b, w in graph["big_depth_edges"]}
                   | {b for a, b, w in graph["big_depth_edges"]})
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
    tasks = [(str(r.key), float(r.mass), by[str(r.key)])
             for r in pop.itertuples(index=False)
             if str(r.key) in by and str(r.key) in set(nodes)]
    done = {p.stem[2:] for p in OUT.glob("w_*.parquet")}
    todo = [t for t in tasks if t[0] not in done]
    print(f"nodes {len(tasks)} done {len(done)} todo {len(todo)}", flush=True)
    t0 = time.time()
    meta = []
    for i, (key, mass, spectra) in enumerate(todo, 1):
        t1 = time.time()
        df, m = score_window(key, mass, spectra)
        if df is not None:
            df.to_parquet(OUT / f"w_{key}.parquet", index=False)
        meta.append(m)
        print(f"{i}/{len(todo)} {key} keys {m.get('n_keys')} truth_rank {m.get('truth_rank')} "
              f"{round(time.time() - t1, 1)}s wall {round(time.time() - t0, 1)}s", flush=True)
    old = pd.read_parquet(WORK / "series_t1_meta.parquet") if (WORK / "series_t1_meta.parquet").exists() else pd.DataFrame()
    allm = pd.concat([old, pd.DataFrame(meta)], ignore_index=True).drop_duplicates("key")
    allm.to_parquet(WORK / "series_t1_meta.parquet", index=False)
    print(allm[["n_rows", "n_keys", "truth_rank"]].describe().to_string(), flush=True)
    print("DONE wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
