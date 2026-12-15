"""AN-VETO step 1 (instrument A): dump the analog bench with the features a rank-1 veto needs.

Bench = an_var.md / an_cold.md: 100 held-out timsTOF class-3 truths, +/-10 ppm PubChem tier.
Unlike an_hedge_a_dump.py this keeps the exact base-25 tier order (not just the 20 rows that
survive the 5-slot merge) and the analog-vote decomposition of every row a veto could touch.

Per molecule:
  base25        ik14 keys of the base list, exact tier order
  base_reps     representative SMILES per key
  base_score    amax of each base row (the shipped cell's vote score)
  base_a_mc     modified cosine of the anchor that produced base_score
  base_a_tan    Tanimoto(base row, that anchor)
  truth_rank_base / truth_rank_merged
  cands         top-10 analog-vote keys not in base25, with amax, argmax anchor mc + tan,
                tan to the top (highest-cosine) anchor, and SMILES
  n_anchor, top1_mc, truth_score

Run:
  py -3.14 -X utf8 analysis/deepseek/an_veto_dump_a.py --nb analog_var_neighbors_2ad.parquet --out an_veto_a_warm.json --workers 6
  py -3.14 -X utf8 analysis/deepseek/an_veto_dump_a.py --nb an_cold_enveda_neighbors.parquet --out an_veto_a_cold.json --workers 6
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


def row_feat(i, T, sv, cols, mc):
    s = sv * T[i]
    a = int(np.argmax(s))
    return dict(score=float(s[a]), a_mc=float(mc[cols[a]]), a_tan=float(T[i, a]),
                tan_top1=float(T[i, 0]), anchor=int(cols[a]))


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
    truth_rank_base = (base_order.index(key) + 1) if key in base_order else 0

    out = dict(key=key, n_rows=n_rows, n_analog=0, n_new=0, error="",
               base25=base_order, truth_rank_base=truth_rank_base,
               truth_rank_merged=truth_rank_base, reps={k: rep[k][1] for k in base_order if k in rep},
               base_score=[None] * len(base_order), base_a_mc=[None] * len(base_order),
               base_a_tan=[None] * len(base_order), base_tan_top1=[None] * len(base_order),
               cands=[], n_anchor=0, top1_mc=0.0, truth_score=None)

    if not len(analogs):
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
        return out

    A = A[keep]
    raw_w = raw_w[keep]
    out["n_analog"] = int(len(keep))
    out["n_anchor"] = int(len(keep))
    order = np.argsort(-(raw_w ** 4), kind="stable")
    cols = order[:5]
    out["top1_mc"] = float(raw_w[cols[0]])
    ms = raw_w[cols]                      # anchor cosines in cols order (0 = top1)

    sumE = E.sum(1, dtype=np.float64)
    sumA = A[cols].sum(1, dtype=np.float64)
    ix = np.where(ok)[0]
    inter = E[ix] @ A[cols].T

    # dense T for the rows we need only: base rows + truth + vote candidates
    bset = set(base_order)

    def dense_T(smis_needed):
        outT = np.full((len(smis_needed), len(cols)), np.nan)
        for r, smi in enumerate(smis_needed):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            fp = gen.GetFingerprintAsNumPy(mol).astype(np.float64)
            nf = float(fp.sum())
            inter = A[cols].astype(np.float64) @ fp
            na = A[cols].sum(1).astype(np.float64)
            outT[r] = inter / (nf + na - inter + 1e-9)
        return outT

    # base rows: use the representative SMILES of each key (same identity the tier dedupe uses)
    base_smi = [rep[k][1] if k in rep else None for k in base_order]
    Tb = dense_T([s if s is not None else "" for s in base_smi])
    for r, k in enumerate(base_order):
        if base_smi[r] is None or not np.isfinite(Tb[r]).any():
            continue
        f = row_feat(r, Tb, (ms ** 4), np.arange(len(cols)), ms)
        out["base_score"][r] = f["score"]
        out["base_a_mc"][r] = f["a_mc"]
        out["base_a_tan"][r] = f["a_tan"]
        out["base_tan_top1"][r] = f["tan_top1"]

    # vote order over the whole window (amax with the deployed weights)
    sv = ms ** 4
    T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
    amax = np.full(n_rows, -np.inf, np.float64)
    amax[ix] = (T * sv[None, :]).max(1)
    cand_order = dedup_order(keys, amax)

    # truth's own score, if present in the window (diagnostic only, never a candidate)
    if key in keys:
        it = keys.index(key)
        if np.isfinite(amax[it]):
            out["truth_score"] = float(amax[it])

    new = [c for c in cand_order if c not in bset][:10]
    Ts = dense_T([rep[c][1] for c in new])
    for r, k in enumerate(new):
        if not np.isfinite(Ts[r]).any():
            continue
        f = row_feat(r, Ts, sv, np.arange(len(cols)), ms)
        out["cands"].append(dict(key=k, smiles=rep[k][1], score=f["score"], a_mc=f["a_mc"],
                                 a_tan=f["a_tan"], tan_top1=f["tan_top1"], anchor=f["anchor"]))
    # merged list (shipped 5 inserts) for reproduction of the analog-bench baseline
    nn = [c["key"] for c in out["cands"][:5]]
    merged = merged_list(base_order, nn)
    out["n_new"] = len(nn)
    out["truth_rank_merged"] = (merged.index(key) + 1) if key in merged else 0
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_var_neighbors_2ad.parquet")
    ap.add_argument("--out", default="an_veto_a_warm.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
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
    if a.limit:
        tasks = tasks[:a.limit]
    print("tasks", len(tasks), "with analogs", sum(1 for t in tasks if t[3]), "workers", a.workers,
          flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    bad = df[df.error.fillna("") != ""] if "error" in df else df.iloc[0:0]
    if len(bad):
        print(bad[["key", "error"]].to_string())
    ok = df[df.error.fillna("") == ""] if "error" in df else df
    print("n", len(ok), "base top1", float((ok.truth_rank_base == 1).mean()),
          "base mrr25", float(np.where(ok.truth_rank_base.between(1, 25),
                                       1 / ok.truth_rank_base.clip(lower=1), 0).mean()),
          "shipped-merged mrr25", float(np.where(ok.truth_rank_merged.between(1, 25),
                                                 1 / ok.truth_rank_merged.clip(lower=1), 0).mean()),
          "absent(base)", int((ok.truth_rank_base == 0).sum()))
    (WORK / a.out).write_text(json.dumps(dict(nb=a.nb, n=len(ok), rows=ok.to_dict("records")),
                                         indent=1), encoding="utf-8")
    print("saved", WORK / a.out, "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
