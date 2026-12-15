"""MS2Query-style analog scoring on the big_depth tier bench (CLEAN, group-excluded).

Per molecule (same 100 held-out timsTOF class-3 truths as big_depth_bench.py):
  neighbours  = top-K library keys from analog_neighbors.parquet (own key + canonical re-key removed)
  candidate score = weighted structural vote
      amax_k = max_j ( s_j * Tanimoto(cand, analog_j) )        over the top-k neighbours
      amean  = sum_j s_j * Tanimoto / sum_j s_j
      tmax   = max_j Tanimoto (unweighted)
  s_j = modified cosine to the query, optionally sharpened max(0, s - 0.5)

Fusion: z-score the analog score over the window and add lambda * z to the frozen model score
and to the frozen blend (z(model) + 0.15 * pop). Truth rank among distinct PubChem keys.

Also reports the truth's own analog scores (ceiling) and the 5-slot merge MRR used by
big_depth_gain.py: mrr5 = mean(1/(2*rank) if rank <= 5 else 0), gain = 0.4 * 796/897 * mrr5.

Run: py -3.14 -X utf8 analysis/deepseek/analog_bench.py [--limit N] [--workers 8]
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
POP_LAM = 0.15
Q = 796 / 897
MODEL_LAMS = (0.1, 0.2, 0.3, 0.5, 0.75)
BLEND_LAMS = (0.05, 0.1, 0.2)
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


def _z(v, mask):
    v = np.asarray(v, np.float64)
    m = v[mask]
    if not m.size:
        return np.where(mask, 0.0, -np.inf)
    mu, sd = float(m.mean()), float(m.std())
    return np.where(mask, (v - mu) / (sd + 1e-9), -np.inf)


def job(task):
    t0 = time.time()
    key, truth_row, mass, spectra, analogs = task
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
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True

    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = s.cpu().numpy()
    t_model = time.time() - t0

    if truth_row not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows, secs=time.time() - t0)
    tidx = keys.index(truth_row)
    rank_pop, n_unique = _rank(pop, truth_row, keys)
    rank_model, _ = _rank(scores, truth_row, keys)
    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    blend = np.where(finite, (scores - mu) / (sd + 1e-9) + POP_LAM * pop, -np.inf)
    rank_blend, _ = _rank(blend, truth_row, keys)

    # ---- analog block
    A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
    sv = np.zeros(len(analogs), np.float64)
    aok = np.zeros(len(analogs), bool)
    for j, (smi, sc) in enumerate(analogs):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        A[j] = gen.GetFingerprintAsNumPy(mol)
        sv[j] = max(0.0, float(sc))
        aok[j] = True
    A, sv = A[aok], sv[aok]
    tmax_all = np.zeros(n_rows)
    amax_all = np.zeros(n_rows)
    amean = np.zeros(n_rows)
    amax_k = {k: np.zeros(n_rows) for k in (1, 5, 10, 30)}
    amax_sharp = np.zeros(n_rows)
    if len(A):
        sumE = E.sum(1, dtype=np.float64)
        sumA = A.sum(1, dtype=np.float64)
        ix = np.where(ok)[0]
        inter = E[ix] @ A.T
        T = inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9)
        T = np.clip(T, 0.0, 1.0)
        tmax_all[ix] = T.max(1)
        amax_all[ix] = (T * sv[None, :]).max(1)
        amean[ix] = (T @ sv) / (sv.sum() + 1e-9)
        order = np.argsort(-sv)
        for k in amax_k:
            cols = order[:k]
            amax_k[k][ix] = (T[:, cols] * sv[None, cols]).max(1)
        ssh = np.maximum(0.0, sv - 0.5)
        if ssh.sum() > 0:
            amax_sharp[ix] = (T * ssh[None, :]).max(1)

    arms = dict(amax=amax_all, amean=amean, amax_k1=amax_k[1], amax_k5=amax_k[5],
                amax_k10=amax_k[10], amax_k30=amax_k[30], amax_sharp=amax_sharp, tmax=tmax_all)
    out = dict(key=key, truth_row=truth_row, n_rows=n_rows, n_unique=n_unique,
               rank_pop=rank_pop, rank_model=rank_model, rank_blend=rank_blend,
               n_analog=len(A), truth_tmax=float(tmax_all[tidx]), truth_amax=float(amax_all[tidx]),
               truth_top1_modcos=float(analogs[0][1]) if analogs else 0.0,
               secs=time.time() - t0, t_model=round(t_model, 2))

    zm = _z(scores, finite)
    zb = _z(blend, np.isfinite(blend))
    for name, v in arms.items():
        rank, _ = _rank(v, truth_row, keys)
        out["rank_" + name] = rank
        z = _z(v, ok)
        for i, lam in enumerate(MODEL_LAMS, 1):
            out[f"rank_m{i}_{name}"] = _rank(np.where(finite, zm + lam * z, -np.inf), truth_row, keys)[0]
        for i, lam in enumerate(BLEND_LAMS, 1):
            out[f"rank_b{i}_{name}"] = _rank(np.where(np.isfinite(blend), zb + lam * z, -np.inf), truth_row, keys)[0]
    print("done", key, n_rows, round(time.time() - t0, 1), flush=True)
    return out


def metrics(df):
    base = {}
    for col in ("rank_pop", "rank_model", "rank_blend"):
        r = df[col].astype(float)
        base[col] = dict(n=int(r.notna().sum()), top1=float((r <= 1).mean()), top5=float((r <= 5).mean()),
                         top25=float((r <= 25).mean()), top60=float((r <= 60).mean()),
                         mrr25=float((1 / r.where(r <= 25)).fillna(0).mean()),
                         mrr5=float((1 / r.where(r <= 5)).fillna(0).mean()),
                         median_rank=float(r.median()))
    mrr5m = {}
    for col in [c for c in df.columns if c.startswith("rank_")]:
        r = df[col].astype(float)
        mrr5m[col] = float((1 / (2 * r.where(r <= 5))).fillna(0).mean())
    return base, mrr5m


def boot(df, arm, basecol, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    ra = df[arm].astype(float).fillna(1e6).values
    rb = df[basecol].astype(float).fillna(1e6).values
    n = len(ra)

    def m(r):
        return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)

    da, db = m(ra), m(rb)
    idx = rng.integers(0, n, (n_boot, n))
    d = (da[idx] - db[idx]).mean(1)
    lo90, hi90 = np.quantile(d, [0.05, 0.95])
    lo95, hi95 = np.quantile(d, [0.025, 0.975])
    return dict(mean=float(da.mean() - db.mean()), lo90=float(lo90), hi90=float(hi90),
                lo95=float(lo95), hi95=float(hi95), p_le0=float((d <= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="analog_bench.json")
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

    nb = pd.read_parquet(WORK / "analog_neighbors.parquet")
    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))

    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)], ana.get(str(r.key), []))
             for r in pop.itertuples(index=False) if str(r.key) in by]
    rng = np.random.default_rng(0)
    if args.limit and args.limit < len(tasks):
        ix = rng.choice(len(tasks), args.limit, replace=False)
        tasks = [tasks[i] for i in ix]
    print("tasks", len(tasks), "with analogs", sum(1 for t in tasks if t[4]),
          "median neighbors", int(np.median([len(t[4]) for t in tasks])), "workers", args.workers, flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    sec = time.time() - t0
    print("wall", round(sec, 1), flush=True)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    base, mrr5m = metrics(df)
    print(json.dumps(base, indent=2))
    print("5-slot merge mrr5 / gain")
    for c, v in mrr5m.items():
        print(f"  {c:22s} {v:.5f}  gain {0.4 * Q * v:+.5f}")

    bm = {"model": "rank_model", "blend": "rank_blend"}
    cis = {}
    for name in sorted({c.split("_", 2)[2] for c in df.columns if c.startswith("rank_m1_")}):
        for i in range(1, len(MODEL_LAMS) + 1):
            arm = f"rank_m{i}_{name}"
            if arm in df:
                cis[arm] = boot(df, arm, "rank_model")
    for i in range(1, len(BLEND_LAMS) + 1):
        arm = f"rank_b{i}_amax"
        if arm in df:
            cis[arm] = boot(df, arm, "rank_blend")
    print("\npaired bootstrap vs base (5-slot mrr delta, 4000 draws)")
    for k, v in sorted(cis.items(), key=lambda kv: -kv[1]["mean"])[:12]:
        print(f"  {k:22s} mean {v['mean']:+.5f} 90% [{v['lo90']:+.5f},{v['hi90']:+.5f}] p<=0 {v['p_le0']:.3f}")

    truth = df[["key", "rank_model", "rank_blend", "rank_amax", "truth_tmax", "truth_amax", "truth_top1_modcos", "n_analog"]]
    print("\ntruth analog diagnostics")
    print(truth[["truth_tmax", "truth_amax", "truth_top1_modcos"]].describe().to_string())
    print("truth in analog top5/25/60:",
          float((df.rank_amax <= 5).mean()), float((df.rank_amax <= 25).mean()), float((df.rank_amax <= 60).mean()))

    out = dict(n_tasks=len(df), wall_secs=sec, workers=args.workers,
               model_lams=list(MODEL_LAMS), blend_lams=list(BLEND_LAMS),
               metrics=base, mrr5_merge=mrr5m, boot=cis, rows=df.to_dict("records"))
    (WORK / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / args.out)


if __name__ == "__main__":
    main()
