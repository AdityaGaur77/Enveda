"""AN-HEDGE step 1 (instrument A): dump the shipped-analog merged list per bench molecule.

Bench = an_var.md / an_cold.md: 100 held-out timsTOF class-3 truths, +/-10 ppm PubChem tier,
base list = tier top-25 by the frozen model score (InChIKey-14 dedupe), deployed analog vote
(cos**4, k=5 anchors) inserted at output ranks 2,4,6,8,10 -- the shipped cell's merge.

Emits one JSON per scenario with, per molecule:
  key, n_analog, merged25 (ik14 keys, shipped merge order, ranks 1..25),
  reps (key -> representative SMILES of the best-scoring tier row for that key),
  kinds ('base'/'new' per merged position), truth_rank (shipped merge, 0 if outside 25),
  n_new (inserted count).

Run: py -3.14 -X utf8 analysis/deepseek/an_hedge_a_dump.py --nb analog_var_neighbors_2ad.parquet --out an_hedge_a_warm.json
     py -3.14 -X utf8 analysis/deepseek/an_hedge_a_dump.py --nb an_cold_enveda_neighbors.parquet --out an_hedge_a_cold.json
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab

WORK = ab.WORK
POS = (2, 4, 6, 8, 10)


def dedup_order(keys, scores, top=None):
    best = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if not np.isfinite(v):
            continue
        if k not in best or v > best[k]:
            best[k] = v
    order = sorted(best, key=lambda k: (-best[k], k))
    return order[:top] if top else order


def merged_list(base_order, new, positions=POS):
    """The shipped cell's merge (analog_variants.merged_rank, as a list): new[j] at 1-based positions[j]."""
    out, ib, j = [], 0, 0
    for pos in range(1, 26):
        if j < len(new) and positions[j] == pos:
            out.append(new[j])
            j += 1
        elif ib < len(base_order):
            out.append(base_order[ib])
            ib += 1
        else:
            break
    return out


def job(task):
    t0 = time.time()
    key, mass, spectra, analogs = task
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

    E = np.zeros((n_rows, cfg["fp_bits"]), np.float32)
    ok = np.zeros(n_rows, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows)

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

    base_order = dedup_order(keys, scores, top=25)
    rep = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if np.isfinite(v) and (k not in rep or v > rep[k][0]):
            rep[k] = (v, smis[i])

    out = dict(key=key, n_rows=n_rows, n_analog=0, n_new=0, error="")
    if not len(analogs):
        merged = merged_list(base_order, [])
        out.update(merged25=merged, kinds=["base"] * len(merged),
                   reps={k: rep[k][1] for k in merged if k in rep},
                   truth_rank=(merged.index(key) + 1) if key in merged else 0, secs=time.time() - t0)
        return out

    A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
    raw_w = np.zeros(len(analogs), np.float64)
    aok = np.zeros(len(analogs), bool)
    for j, (smi, mc) in enumerate(analogs):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        A[j] = gen.GetFingerprintAsNumPy(mol)
        raw_w[j] = max(0.0, float(mc))
        aok[j] = True
    keep = np.where(aok)[0]
    if not len(keep):
        merged = merged_list(base_order, [])
        out.update(merged25=merged, kinds=["base"] * len(merged),
                   reps={k: rep[k][1] for k in merged if k in rep},
                   truth_rank=(merged.index(key) + 1) if key in merged else 0, secs=time.time() - t0)
        return out
    out["n_analog"] = len(keep)
    A = A[keep]
    raw_w = raw_w[keep]
    sv = raw_w ** 4                      # deployed cos**4 weights
    order = np.argsort(-sv, kind="stable")
    cols = order[:5]                     # deployed kmax=5
    sumE = E.sum(1, dtype=np.float64)
    sumA = A[cols].sum(1, dtype=np.float64)
    ix = np.where(ok)[0]
    inter = E[ix] @ A[cols].T
    T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
    amax = np.full(n_rows, -np.inf, np.float64)
    amax[ix] = (T * sv[None, cols]).max(1)

    cand = dedup_order(keys, amax)
    bset = set(base_order)
    new = [c for c in cand if c not in bset][:len(POS)]
    merged = merged_list(base_order, new)
    kinds = []
    posset = {p: j for j, p in enumerate(POS)}
    for pos in range(1, len(merged) + 1):
        kinds.append("new" if pos in posset and posset[pos] < len(new) else "base")
    out.update(n_analog=len(keep), n_new=len(new), merged25=merged, kinds=kinds,
               reps={k: rep[k][1] for k in merged if k in rep},
               truth_rank=(merged.index(key) + 1) if key in merged else 0, secs=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_var_neighbors_2ad.parquet")
    ap.add_argument("--out", default="an_hedge_a_warm.json")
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

    nb = pd.read_parquet(WORK / a.nb)
    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))

    tasks = [(str(r.key), float(r.mass), by[str(r.key)], ana.get(str(r.key), []))
             for r in pop.itertuples(index=False) if str(r.key) in by]
    print("tasks", len(tasks), "with analogs", sum(1 for t in tasks if t[3]), "workers", a.workers, flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    if "error" in df:
        bad = df[df.error.fillna("") != ""]
        if len(bad):
            print(bad[["key", "error"]].to_string())
        ok = df[df.error.fillna("") == ""]
    else:
        ok = df
    r = ok.truth_rank.astype(float)
    print("n", len(ok), "shipped: top1", float((r == 1).mean()), "top5", float((r.between(1, 5)).mean()),
          "mrr5", float(np.where(r.between(1, 5), 1 / (2 * r.clip(lower=1)), 0).mean()),
          "mrr25", float(np.where(r.between(1, 25), 1 / r.clip(lower=1), 0).mean()),
          "absent", int((r == 0).sum()))
    (WORK / a.out).write_text(json.dumps(dict(nb=a.nb, n=len(ok), rows=ok.to_dict("records")),
                                         indent=1), encoding="utf-8")
    print("saved", WORK / a.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
