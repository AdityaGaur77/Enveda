"""Variant sweep for the analog channel on the big_depth bench (CLEAN).

Measures, from work/analog_var_neighbors_{2ad,3ad}.parquet:
  (a) fusion with tier z at lambda 0.5 / 0.75 / 1.0
  (b) linear cos vs cos**4 weights
  (c) kmax 3/5/8 and insertion positions (2,4,6,8,10), (1,2,4,6,8), (2,3,4,5,6)
  (d) the 3-adduct retrieval ([M+Na]+ library entries + Na query spectra)

Two numbers per variant:
  bench = the frozen analog.md arithmetic, 1/(2*rank_analogue) for rank<=5 (what +0.0775 means)
  exact = the rank the shipped cell would actually produce, merging into the model's 25-key list
          (insertions shift the truth down when it is already in that list)
Base is the v66 SIM tier ranking (rank_model); gain = 0.4*796/897*mrr5.

Usage: py -3.14 -X utf8 analysis/deepseek/analog_variants.py --nb <parquet> --out <json>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab

WORK = ab.WORK
POS_BASE = (2, 4, 6, 8, 10)


def merged_rank(base_keys, new_keys, positions, truth):
    """Rank of `truth` after inserting new_keys[j] at 1-based positions[j] into base_keys (25 cap)."""
    tgt = None
    ib = j = 0
    for pos in range(1, 26):
        if j < len(new_keys) and positions[j] == pos:
            if new_keys[j] == truth:
                tgt = pos
            j += 1
        elif ib < len(base_keys):
            if base_keys[ib] == truth:
                tgt = pos
            ib += 1
        else:
            break
    return tgt


def dedup_order(keys, scores, top=None):
    best = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if not np.isfinite(v):
            continue
        if k not in best or v > best[k]:
            best[k] = v
    order = sorted(best, key=lambda k: (-best[k], k))
    if top:
        order = order[:top]
    return order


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

    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    zm = np.where(finite, (scores - mu) / (sd + 1e-9), -np.inf)
    base_order = dedup_order(keys, scores, top=25)
    rank_model = base_order.index(key) + 1 if key in base_order else None
    in_base = rank_model is not None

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
    A, raw_w = A[aok], raw_w[aok]

    out = dict(key=key, n_rows=n_rows, n_analog=len(A), rank_model=rank_model)
    if not len(A):
        return out
    sumE = E.sum(1, dtype=np.float64)
    sumA = A.sum(1, dtype=np.float64)
    ix = np.where(ok)[0]
    inter = E[ix] @ A.T
    T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)

    variants = {}
    famax = {}
    for pow_ in (1, 4):
        sv = raw_w ** pow_
        order = np.argsort(-sv, kind="stable")
        for k in (3, 5, 8):
            amax = np.zeros(n_rows)
            cols = order[:k]
            amax[ix] = (T[:, cols] * sv[None, cols]).max(1)
            amax[~ok] = -np.inf
            famax[(pow_, k)] = amax
    out["truth_top1_modcos"] = float(analogs[0][1]) if analogs else 0.0

    def add(name, pow_, k, positions, base=None):
        amax = famax[(pow_, k)]
        cand = dedup_order(keys, amax)
        new = [c for c in cand if c not in set(base_order if base is None else base)]
        rank_exact = merged_rank(base_order if base is None else base, new[:len(positions)], positions, key)
        rank_bench = (cand.index(key) + 1) if key in cand else None
        variants[name] = dict(rank_exact=rank_exact, rank_bench=rank_bench, new=len(new))

    add("k5_246810_pow4", 4, 5, POS_BASE)
    add("k5_246810_pow1", 1, 5, POS_BASE)
    add("k3_246_pow4", 4, 3, (2, 4, 6))
    add("k8_246810121416_pow4", 4, 8, (2, 4, 6, 8, 10, 12, 14, 16))
    add("k5_12468_pow4", 4, 5, (1, 2, 4, 6, 8))
    add("k5_23456_pow4", 4, 5, (2, 3, 4, 5, 6))
    add("k5_12468_pow1", 1, 5, (1, 2, 4, 6, 8))
    add("k5_23456_pow1", 1, 5, (2, 3, 4, 5, 6))
    add("k3_124_pow1", 1, 3, (1, 2, 4))
    add("k8_246810121416_pow1", 1, 8, (2, 4, 6, 8, 10, 12, 14, 16))

    # pure analogue order over the tier, padded from the base list to 25
    for pow_, tag in ((4, "pow4"), (1, "pow1")):
        amax = famax[(pow_, 5)]
        order_a = dedup_order(keys, amax)
        r_bench = (order_a.index(key) + 1) if key in order_a else None
        top = order_a[:25]
        seen_top = set(top)
        padded = (top + [b for b in base_order if b not in seen_top])[:25]
        r_exact = (padded.index(key) + 1) if key in padded else None
        variants[f"pureanalog_{tag}"] = dict(rank_exact=r_exact, rank_bench=r_bench,
                                             new=len(order_a), in_analog25=int(r_bench is not None and r_bench <= 25))

    # (a) fusion: rerank the window by z(model) + lambda*z(analogue); single list, no insertion
    for lam in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
        for pow_, tag in ((4, "pow4"), (1, "pow1")):
            amax = famax[(pow_, 5)]
            za = ab._z(amax, ok)
            fused = np.where(finite, zm + lam * za, -np.inf)
            order = dedup_order(keys, fused)
            rank = order.index(key) + 1 if key in order else None
            variants[f"fuse{lam:g}_{tag}"] = dict(rank_exact=rank, rank_bench=rank, new=0)
            if lam == 0.75 and pow_ == 4:
                # hybrid: fused base order + insertion at 2,4,6,8,10
                add("fuse0.75_pow4_insert", 4, 5, POS_BASE, base=order[:25])

    out["variants"] = variants
    out["secs"] = round(time.time() - t0, 1)
    print("done", key, n_rows, out["secs"], flush=True)
    return out


def summarise(df, cols):
    res = {}
    base_r = df.rank_model.astype(float)
    base_m = np.where(base_r <= 5, 1 / (2 * np.maximum(base_r, 1)), 0.0)
    for c in cols:
        r = df[c].astype(float)
        m = np.where(r.notna() & (r <= 5), 1 / (2 * np.maximum(r, 1)), 0.0)
        res[c] = dict(top1=float((r == 1).mean()), top5=float((r <= 5).mean()),
                      median=float(r.median()) if r.notna().any() else None,
                      mrr5=float(m.mean()), gain=0.4 * ab.Q * float(m.mean()),
                      rescued=int((((base_r > 5) | base_r.isna()) & (r <= 5)).sum()),
                      broken=int(((base_r <= 5) & ~(r <= 5)).sum()))
    return res, base_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_var_neighbors_2ad.parquet")
    ap.add_argument("--out", default="analog_variants_2ad.json")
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
    from multiprocessing import Pool
    with Pool(a.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())
    sec = time.time() - t0

    ranks = {}
    for v in df.variants.dropna().iloc[0]:
        for kind in ("rank_exact", "rank_bench"):
            ranks[(v, kind)] = df.variants.apply(lambda d: d.get(v, {}).get(kind) if isinstance(d, dict) else None)
    wide = pd.DataFrame({f"{v}|{kind}": ranks[(v, kind)] for v in df.variants.dropna().iloc[0]
                         for kind in ("rank_exact", "rank_bench")})
    wide.insert(0, "rank_model", df.rank_model)
    wide.insert(1, "key", df.key)

    print("wall", round(sec, 1), flush=True)
    summary = {}
    for kind in ("rank_exact", "rank_bench"):
        cols = [f"{v}|{kind}" for v in df.variants.dropna().iloc[0]]
        s, base_m = summarise(wide, cols)
        summary[kind] = s
        print("\n===", kind, " (base model mrr5 %.5f)" % base_m.mean())
        for c, v in sorted(s.items(), key=lambda kv: -kv[1]["mrr5"]):
            name = c.split("|")[0]
            print(f"  {name:28s} top1 {v['top1']:.2f} top5 {v['top5']:.2f} med {str(v['median']):>6s} "
                  f"mrr5 {v['mrr5']:.5f} gain {v['gain']:+.5f}  resc {v['rescued']:3d} brk {v['broken']:3d}")

    # paired bootstrap vs rank_model for the main arms
    rng = np.random.default_rng(7)
    boot = {}
    n = len(wide)
    base_r = wide.rank_model.astype(float).fillna(1e6).values
    base_m = np.where(base_r <= 5, 1 / (2 * np.maximum(base_r, 1)), 0.0)
    idx = rng.integers(0, n, (4000, n))
    for kind in ("rank_exact", "rank_bench"):
        for v in df.variants.dropna().iloc[0]:
            r = wide[f"{v}|{kind}"].astype(float).fillna(1e6).values
            m = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
            d = (m[idx] - base_m[idx]).mean(1)
            boot[f"{v}|{kind}"] = dict(mean=float(m.mean() - base_m.mean()),
                                       lo95=float(np.quantile(d, 0.025)), hi95=float(np.quantile(d, 0.975)),
                                       p_le0=float((d <= 0).mean()))
    print("\npaired bootstrap vs rank_model, 95%% (mrr5 delta)")
    for k, v in sorted(boot.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {k:44s} {v['mean']:+.5f} [{v['lo95']:+.5f},{v['hi95']:+.5f}] p<=0 {v['p_le0']:.3f}")

    out = dict(n_tasks=len(df), wall_secs=sec, workers=a.workers, nb=a.nb,
               summary=summary, boot=boot, rows=wide.to_dict("records"))
    (WORK / a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("saved", WORK / a.out)


if __name__ == "__main__":
    main()
