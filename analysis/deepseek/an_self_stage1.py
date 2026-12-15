"""AN-SELF stage 1: cache the model's +/-10 ppm tier scoring per bench query.

For each of the 100 big_depth truths this writes work/an_self/cache/<key>.npz with
  E     packed Morgan-r2 bits of every tier window row (n_rows x 2048 -> 256 B/row)
  s     the frozen v66 SIM score of every window row (float32)
  ok    parse-ok mask
  meta  n_rows, truth_idx, rank_model, base_order (top-25 InChIKey14), gap_z, z1, top1 row/key
so stage 2 can re-score the same windows under any anchor set with numpy only (no model re-run).

Exactly the analog_bench/analog_variants arithmetic: same _init, _window, spectra[:3], E/scores,
dedup_order. Verified by reproducing rank_model mrr5 = 0.0135 and the shipped arm on the var list.

Run: py -3.14 -X utf8 analysis/deepseek/an_self_stage1.py [--workers 6]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
import analog_bench as ab
import analog_variants as av

WORK = ab.WORK
CACHE = WORK / "an_self" / "cache"


def job(task):
    t0 = time.time()
    key, mass, spectra = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    keys = [ab._W["ik"][lo + i].decode("ascii", "ignore") for i in range(n_rows)]

    cfg = ab._W["cfg"]
    model = ab._W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = ab._W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = ab._W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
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

    E = np.zeros((n_rows, cfg["fp_bits"]), np.uint8)
    ok = np.zeros(n_rows, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    if not (E.max(initial=0) <= 1):
        return dict(key=key, error="fingerprint not binary")

    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix].astype(np.float32), dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = s.cpu().numpy()

    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    order = av.dedup_order(keys, scores)            # full analog-style order, max score per ik14
    base_order = order[:25]
    rank_model = base_order.index(key) + 1 if key in base_order else None
    s1 = float(scores.max())
    s2 = float(scores[keys.index(order[1])]) if len(order) > 1 else float("-inf")
    top1_key = order[0]
    top1_row = keys.index(top1_key)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE / f"{key}.npz",
        E=np.packbits(E, axis=1), s=scores.astype(np.float32), ok=ok.astype(np.uint8),
        n_rows=np.int64(n_rows), truth_idx=np.int64(keys.index(key) if key in keys else -1),
        top1_row=np.int64(top1_row),
    )
    meta = dict(key=key, n_rows=n_rows, n_unique=len(order), rank_model=rank_model,
                s1=s1, s2=s2, mu=mu, sd=sd, z1=(s1 - mu) / (sd + 1e-9),
                gap_z=(s1 - s2) / (sd + 1e-9), top1_key=top1_key,
                top1_smiles=smis[top1_row], truth_present=int(key in keys),
                base_order=";".join(base_order), secs=round(time.time() - t0, 1))
    print("done", key, n_rows, "gap_z %.3f z1 %.3f rank_model %s" % (meta["gap_z"], meta["z1"], rank_model),
          round(time.time() - t0, 1), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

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
    tasks = [(str(r.key), float(r.mass), by[str(r.key)]) for r in pop.itertuples(index=False)
             if str(r.key) in by]
    print("tasks", len(tasks), "workers", a.workers, flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())
    df.to_parquet(WORK / "an_self" / "stage1_meta.parquet", index=False)
    print("wall", round(time.time() - t0, 1), "s ->", WORK / "an_self" / "stage1_meta.parquet")


if __name__ == "__main__":
    main()
