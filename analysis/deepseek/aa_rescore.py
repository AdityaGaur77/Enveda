"""Check 3: re-measure the analogue channel under the notebook's deployed choices.

Variants on the SAME retrieved neighbour list (work/analog_neighbors.parquet):
    weight   : cos          (benched)  |  cos^4   (notebook network_scores_net)
    combine  : max_j        (benched)  |  sum_j   (notebook)
    adduct   : any          (benched)  |  same-adduct only ([M+H]+/[M-H]-; notebook
                library_raw_edges only searches a query in its own adduct)

Scores candidates in the PubChem +/-10 ppm tier and reports the 5-slot merge gain.
Base ranks are read from work/analog_bench.json (rank_model), so no neural re-run.

Run: py -3.14 -X utf8 analysis/deepseek/aa_rescore.py [--workers 8]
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
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
WORK = ROOT / "analysis/deepseek/work"
PPM = 10.0
Q = 796 / 897
NUM = 10.0 ** 6
_W = {}
ADDUCTS = ["[M+H]+", "[M-H]-"]


def _init():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _W["Chem"] = Chem
    _W["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _W["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    _W["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    _W["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")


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
            return r
    return None


def score_candidate(E, ok, A, weights, aggregate):
    """weights: per-analogue weight vector; aggregate 'max' or 'sum'."""
    n = len(E)
    out = np.zeros(n)
    if not len(A):
        return out
    sumE = E.sum(1, dtype=np.float64)
    sumA = A.sum(1, dtype=np.float64)
    ix = np.where(ok)[0]
    inter = E[ix] @ A.T
    T = inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9)
    T = np.clip(T, 0.0, 1.0)
    W = T * weights[None, :]
    if aggregate == "max":
        out[ix] = W.max(1)
    else:
        out[ix] = W.sum(1)
    return out


def job2(task):
    t0 = time.time()
    key, truth_row, mass, analogs, keys = task
    Chem, gen = _W["Chem"], _W["gen"]
    lo, hi, smis = _window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    E = np.zeros((n_rows, 2048), np.float32)
    ok = np.zeros(n_rows, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True

    A, sv, ad = [], [], []
    for smi, sc, adduct in analogs:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        A.append(gen.GetFingerprintAsNumPy(mol))
        sv.append(max(0.0, float(sc)))
        ad.append(adduct)
    A = np.asarray(A, np.float32) if A else np.zeros((0, 2048), np.float32)
    sv = np.asarray(sv, np.float64)
    ad = np.asarray(ad, dtype=object)

    order = np.argsort(-sv)
    out = dict(key=key, truth_row=truth_row, n_rows=n_rows, n_analog=int(len(sv)))
    masks = {
        "any": np.ones(len(sv), bool),
        "same": np.array([a in ADDUCTS for a in ad], bool),
    }
    if len(sv):
        for mname, mask in masks.items():
            cols = order[mask[order]][:5]
            out[f"n_{mname}_k5"] = int(len(cols))
            if not len(cols):
                continue
            for expo in (1.0, 4.0):
                w = sv[cols] ** expo
                for agg in ("max", "sum"):
                    sc = score_candidate(E, ok, A[cols], w, agg)
                    out[f"rank_{mname}_e{int(expo)}_{agg}"] = _rank(sc, truth_row, keys)
    out["secs"] = time.time() - t0
    return out


def mrr5(r):
    r = np.asarray(r, float)
    return float(np.nanmean(np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="aa_rescore.json")
    a = ap.parse_args()

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    nb = pd.read_parquet(WORK / "analog_neighbors.parquet")
    win = pd.read_parquet(WORK / "big_depth_windows.parquet")
    base = pd.DataFrame(json.loads((WORK / "analog_bench.json").read_text())["rows"]).set_index("key")
    print("pop", len(pop), "neighbours", len(nb), "windows", len(win), flush=True)

    # window keys: the pc_ik14 keys are in big_depth_windows? no -- read the tier npy
    # analog_bench.py reads pc_ik14 from the popularity bundle
    POPB = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
    ikarr = np.load(POPB / "pc_ik14.npy", mmap_mode="r")
    win_lo = win.set_index("key").lo.to_dict()
    win_hi = win.set_index("key").hi.to_dict()

    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos), str(r.libadduct)))

    tasks = []
    for r in pop.itertuples(index=False):
        k = str(r.key)
        lo, hi = int(win_lo[k]), int(win_hi[k])
        keys = [ikarr[i].decode("ascii", "ignore") for i in range(lo, hi)]
        tasks.append((k, k, float(r.mass), ana.get(k, []), keys))
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as P:
        res = P.map(job2, tasks, chunksize=1)
    df = pd.DataFrame(res)
    print("wall", round(time.time() - t0, 1), flush=True)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    cols = [c for c in df.columns if c.startswith("rank_")]
    print("\narm                          mrr5    gain")
    for c in cols:
        m = mrr5(df[c])
        print(f"  {c:28s} {m:.4f}  {0.4 * Q * m:+.5f}")
    # base
    bm = base.rank_model.astype(float).reindex(df.key).values
    print(f"  {'rank_model (base)':28s} {mrr5(bm):.4f}  {0.4 * Q * mrr5(bm):+.5f}")
    print("\ndelta vs base (tier top-5 mrr5, n=100)")
    for c in cols:
        d = np.where(df[c].astype(float) <= 5, 1 / (2 * np.maximum(df[c].astype(float), 1)), 0) - \
            np.where(bm <= 5, 1 / (2 * np.maximum(bm, 1)), 0)
        print(f"  {c:28s} {np.nanmean(d):+.5f}")
    print("\ntop-5 coverage")
    for c in cols:
        r = df[c].astype(float)
        print(f"  {c:28s} top1 {float((r <= 1).mean()):.2f} top5 {float((r <= 5).mean()):.2f} "
              f"median {r.median():.0f}")
    df.to_csv(WORK / a.out.replace(".json", ".csv"), index=False)
    (WORK / a.out).write_text(json.dumps(dict(rows=res), indent=2), encoding="utf-8")
    print("saved", WORK / a.out)


if __name__ == "__main__":
    main()
