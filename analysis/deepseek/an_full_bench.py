"""AN_FULL bench: price cheap variants of "fuse the analogue vote with a tier neural score".

Arms (all on the big_depth 100-truth tier bench, truth's own key excluded):
  shipped_cos4   the shipped analog cell: top-5 amax (cos**4), inserted at 2,4,6,8,10
  shipped_cos1   same with linear cos weights (free change measured in an_var)
  ins_full{1,4}  insert the top-5 keys of the FULL-window fusion z(model)+lam*z(analog)
  ins_pool1_N    insert the top-5 keys of the fusion computed only over the top-N rows
                 of the analogue vote (i.e. the neural scorer runs on N rows, not the window)
  ins_next5      control: insert the model's own next 5 rows (base ranks 26-30)
  rep_full1      reference: replace the 25-list by the full-window fusion (an_var's +0.0883)
  rep_pool1_N    replace by the pool fusion
  within1        option B: reorder the base 25 by z(base rank prior) + lam*z(analog vote)
  within1_after  option B applied to the shipped output list
  within4_after  same, cos**4 vote

Nothing is written outside analysis/deepseek/work. Truth key excluded (neighbour parquet is
already leak-free; the window dedupe never inserts the truth's own key unless it is a tier row).

Usage: py -3.14 -X utf8 analysis/deepseek/an_full_bench.py --nb analog_var_neighbors_2ad.parquet --out an_full_warm.json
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
Q = ab.Q
POS = (2, 4, 6, 8, 10)
POOLS = (25, 50, 100, 250, 1000, 5000)


def merged_rank(base_keys, new_keys, positions, truth):
    """1-based output rank of `truth` after inserting new_keys[j] at positions[j] into base_keys (25 cap)."""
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
    return order[:top] if top else order


def merge_list(base_keys, new_keys, positions=POS):
    """Exact copy of the shipped _analog_merge, keys only."""
    head, tail = list(base_keys[:len(positions)]), list(base_keys[len(positions):])
    out = []
    for i, item in enumerate(head):
        out.append(item)
        if i < len(new_keys):
            out.append(new_keys[i])
    if len(base_keys) < len(positions):
        out.extend(new_keys[len(base_keys):])
    out.extend(tail)
    seen, dedup = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            dedup.append(s)
    return dedup[:25]


def z(v, mask):
    v = np.asarray(v, np.float64)
    m = v[mask]
    if not m.size:
        return np.where(mask, 0.0, -np.inf)
    return np.where(mask, (v - float(m.mean())) / (float(m.std()) + 1e-9), -np.inf)


def _init_ckpt():
    """ab._init plus an optional alternative checkpoint of the same bundle (env AN_FULL_CKPT)."""
    import os
    ab._init()
    ck = os.environ.get("AN_FULL_CKPT")
    if ck and ck != "best_validation_model.pt":
        torch = ab._W["torch"]
        obj = torch.load(ab.BUNDLE / ck, map_location="cpu", weights_only=True)
        ab._W["model"].load_state_dict(obj["state_dict"])
        ab._W["model"].eval()
        print("checkpoint", ck, flush=True)


def job(task):
    t0 = time.time()
    key, mass, spectra, analogs = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window", secs=time.time() - t0)
    keys = [ab._W["ik"][lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    cfg, model = ab._W["cfg"], ab._W["model"]

    # --- tier neural score over the whole window (the "full-tier neural stage") ----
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
            zq_, pq_ = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(zq_)
            ps.append(pq_)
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

    t_fp = time.time() - t0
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
    t_model = time.time() - t0 - t_fp

    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows, secs=time.time() - t0)
    finite = np.isfinite(scores)
    base_order = dedup_order(keys, scores, top=25)
    rank_model = base_order.index(key) + 1 if key in base_order else None
    out = dict(key=key, n_rows=n_rows, rank_model=rank_model, n_analog=len(analogs),
               t_fp=round(t_fp, 2), t_model=round(t_model, 2), secs=0.0)

    # --- analogue vote (shipped semantics: max_j w_j * Tanimoto, w = max(0,modcos)**pow) ---
    A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
    mc = np.zeros(len(analogs), np.float64)
    aok = np.zeros(len(analogs), bool)
    for j, (smi, c) in enumerate(analogs):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        A[j] = gen.GetFingerprintAsNumPy(mol)
        mc[j] = max(0.0, float(c))
        aok[j] = True
    A, mc = A[aok], mc[aok]
    out["truth_top1_modcos"] = float(mc[0]) if len(mc) else 0.0

    arms = {}
    if not len(A):
        out["arms"] = arms
        out["secs"] = round(time.time() - t0, 1)
        return out

    sumE = E.sum(1, dtype=np.float64)
    sumA = A.sum(1, dtype=np.float64)
    ix = np.where(ok)[0]
    inter = E[ix] @ A.T
    T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
    amax = {}
    for pow_ in (1, 4):
        for k in (5,):
            sv = mc ** pow_
            cols = np.argsort(-sv, kind="stable")[:k]
            v = np.full(n_rows, -np.inf, np.float64)
            v[ix] = (T[:, cols] * sv[None, cols]).max(1)
            amax[pow_] = v

    # ---- shipped arm and its linear-cos twin
    for pow_, tag in ((4, "shipped_cos4"), (1, "shipped_cos1")):
        cand = dedup_order(keys, amax[pow_])
        new = [c for c in cand if c not in set(base_order)][:5]
        arms[tag] = merged_rank(base_order, new, POS, key)

    # ---- control: the model's own next five tier rows
    new = list(base_order[25:30])
    arms["ins_next5"] = merged_rank(base_order, new, POS, key)

    # ---- full-window fusion (reference) + insertion of its new keys
    zm = z(scores, finite)
    for pow_, lam, tag in ((1, 1.0, "1"), (4, 1.0, "4"), (1, 0.75, "1l075")):
        za = z(amax[pow_], ok)
        fused = np.where(finite, zm + lam * za, -np.inf)
        order = dedup_order(keys, fused)
        arms["rep_full" + tag] = (order.index(key) + 1) if key in order[:25] else None
        new = [c for c in order if c not in set(base_order)][:5]
        arms["ins_full" + tag] = merged_rank(base_order, new, POS, key)

    # ---- option A: fusion only over the top-N rows of the analogue vote
    for pow_ in (1, 4):
        za = amax[pow_]
        po = dedup_order(keys, za)
        for N in POOLS:
            pool = po[:N]
            pset = set(pool)
            pidx = np.array([i for i, k in enumerate(keys) if k in pset], dtype=int)
            if not len(pidx):
                continue
            pmask = np.zeros(n_rows, bool)
            pmask[pidx] = np.isfinite(scores[pidx])
            if pmask.sum() < 2:
                continue
            pz = z(scores, pmask * np.isfinite(scores))
            paz = z(za, pmask * np.isfinite(za))
            pf = np.where(pmask & np.isfinite(scores) & np.isfinite(za), pz + 1.0 * paz, -np.inf)
            porder = dedup_order(keys, pf)
            tag = "%s_pool%d" % ("1" if pow_ == 1 else "4", N)
            arms["ins_" + tag] = merged_rank(base_order, [c for c in porder if c not in set(base_order)][:5], POS, key)
            if N in (100, 1000):
                arms["rep_" + tag] = (porder.index(key) + 1) if key in porder[:25] else None

    # ---- option B: reorder rows already in the list, prior = list order (1/(1+rank))
    for pow_ in (1, 4):
        za = amax[pow_]
        for base_keys, tag in ((base_order, "within%d" % pow_),):
            prior = np.array([1.0 / (1 + r) for r in range(len(base_keys))])
            aB = np.array([za[keys.index(k)] if k in keys else -np.inf for k in base_keys])
            okB = np.isfinite(aB)
            f = np.where(okB, z(prior, okB) + 1.0 * z(aB, okB), -np.inf)
            order = dedup_order(base_keys, f)
            arms[tag] = (order.index(key) + 1) if key in order else None

    # ---- popularity-prior fusion (second signal check: is any plausible tier score enough?)
    ls = np.asarray(ab._W["ls"][lo:hi], np.float64) + np.asarray(ab._W["lp"][lo:hi], np.float64)
    if len(ls) == n_rows:
        mask_pop = ok & np.isfinite(ls)
        if mask_pop.any():
            fp_op = z(ls, mask_pop)
            for pow_ in (1,):
                fa = z(amax[pow_], ok)
                fpop = np.where(mask_pop, fp_op + 1.0 * fa, -np.inf)
                order = dedup_order(keys, fpop)
                arms["ins_pop%d" % pow_] = merged_rank(
                    base_order, [c for c in order if c not in set(base_order)][:5], POS, key)

    # ---- option B applied after the shipped insertion
    cand = dedup_order(keys, amax[4])
    new4 = [c for c in cand if c not in set(base_order)][:5]
    shipped_list = merge_list(base_order, new4, POS)

    def reorder_pinned(seq, za, pin, pow_):
        """Reorder seq[pin:] by z(1/(1+rank)) + z(analog), keep seq[:pin] fixed."""
        tail = list(seq[pin:])
        prior = np.array([1.0 / (1 + r) for r in range(pin, len(seq))])
        aB = np.array([za[keys.index(k)] if k in keys else -np.inf for k in tail])
        okB = np.isfinite(aB)
        f = np.where(okB, z(prior, okB) + 1.0 * z(aB, okB), -np.inf)
        return list(seq[:pin]) + dedup_order(tail, f)

    for pow_, tag in ((1, "within1_after"), (4, "within4_after")):
        order = reorder_pinned(shipped_list, amax[pow_], 0, pow_)
        arms[tag] = (order.index(key) + 1) if key in order else None
    for pin in (1, 2, 3):
        for pow_ in (1, 4):
            order = reorder_pinned(shipped_list, amax[pow_], pin, pow_)
            arms["within%d_after_pin%d" % (pow_, pin)] = (order.index(key) + 1) if key in order else None
    for pin in (1, 2):
        order = reorder_pinned(base_order, amax[1], pin, 1)
        arms["within1_pin%d" % pin] = (order.index(key) + 1) if key in order else None

    # ---- same tail reorder, but with the tier neural score added: does the checkpoint buy anything
    #      over the free amax-only reorder (within*_after_pin*)?
    def reorder_pinned_m(seq, pin, use_prior):
        tail = list(seq[pin:])
        prior = np.array([1.0 / (1 + r) for r in range(pin, len(seq))])
        aB = np.array([amax[1][keys.index(k)] if k in keys else -np.inf for k in tail])
        mB = np.array([zm[keys.index(k)] if k in keys else -np.inf for k in tail])
        okB = np.isfinite(aB) & np.isfinite(mB)
        f = np.where(okB, z(aB, okB) + z(mB, okB) + (z(prior, okB) if use_prior else 0.0), -np.inf)
        return list(seq[:pin]) + dedup_order(tail, f)

    for pin in (1, 2):
        for use_prior, tag in ((True, "_m"), (False, "_m0")):
            order = reorder_pinned_m(shipped_list, pin, use_prior)
            arms["within1_after_pin%d%s" % (pin, tag)] = (order.index(key) + 1) if key in order else None

    # ---- the fused design end to end: select the 5 keys by the fusion, then order the tail by it
    za1 = z(amax[1], ok)
    fused1 = np.where(finite, zm + za1, -np.inf)
    newf = [c for c in dedup_order(keys, fused1) if c not in set(base_order)][:5]
    full_list = merge_list(base_order, newf, POS)
    order = reorder_pinned_m(full_list, 1, False)
    arms["insfull_reorder_pin1"] = (order.index(key) + 1) if key in order else None

    out["arms"] = arms
    out["secs"] = round(time.time() - t0, 1)
    print("done", key, n_rows, out["secs"], flush=True)
    return out


def rank_metrics(r):
    r = np.asarray(r, np.float64)
    m5 = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
    m25 = np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)
    return dict(n=int(np.sum(r <= 25)), top1=float(np.mean(r == 1)), top5=float(np.mean(r <= 5)),
                top25=float(np.mean(r <= 25)), mrr5=float(m5.mean()), mrr25=float(m25.mean()),
                gain=float(0.4 * Q * m5.mean()))


def boot_pair(a, b, n_boot=4000, seed=11):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))

    def m5(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)

    def m25(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)

    out = {}
    for name, fn in (("mrr5", m5), ("mrr25", m25)):
        da, db = fn(a), fn(b)
        d = (da[idx] - db[idx]).mean(1)
        out[name] = dict(mean=float(da.mean() - db.mean()),
                         lo95=float(np.quantile(d, 0.025)), hi95=float(np.quantile(d, 0.975)),
                         p_le0=float((d <= 0).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_var_neighbors_2ad.parquet")
    ap.add_argument("--out", default="an_full_warm.json")
    ap.add_argument("--base", default="shipped_cos4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ckpt", default="best_validation_model.pt")
    a = ap.parse_args()
    import os
    os.environ["AN_FULL_CKPT"] = a.ckpt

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
    with Pool(a.workers, initializer=_init_ckpt) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    sec = time.time() - t0
    print("wall", round(sec, 1), flush=True)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    arm_names = sorted({k for d in df.arms if isinstance(d, dict) for k in d})
    wide = pd.DataFrame({c: df.arms.apply(lambda d: (d.get(c) if isinstance(d, dict) else None))
                         for c in arm_names})
    wide.insert(0, "rank_model", df.rank_model)
    wide.insert(1, "key", df.key)
    wide["rank_model"] = wide.rank_model.astype(float)

    summary = {}
    for c in ["rank_model"] + arm_names:
        summary[c] = rank_metrics(wide[c].astype(float).fillna(np.nan).values)
    print("\nbase model mrr5 %.5f mrr25 %.5f" % (summary["rank_model"]["mrr5"], summary["rank_model"]["mrr25"]))
    print("arm                           top1  top5  top25  mrr5     gain     mrr25    | vs base mrr25 [95%]")
    base_r = wide["rank_model"].astype(float).values
    base_c = wide[a.base].astype(float).values
    boot = {}
    for c in arm_names:
        r = wide[c].astype(float).values
        s = summary[c]
        b = boot_pair(r, base_r)
        boot[c] = dict(vs_model=b, vs_base=boot_pair(r, base_c))
        bs = boot[c]["vs_model"]["mrr25"]
        print(f"  {c:28s} {s['top1']:.2f}  {s['top5']:.2f}  {s['top25']:.2f}  {s['mrr5']:.5f}  {s['gain']:+.5f}  {s['mrr25']:.5f}"
              f"  | {bs['mean']:+.5f} [{bs['lo95']:+.5f},{bs['hi95']:+.5f}]")

    print("\npaired vs %s" % a.base)
    for c in arm_names:
        v = boot[c]["vs_base"]["mrr25"]
        print(f"  {c:28s} dMRR25 {v['mean']:+.5f} [{v['lo95']:+.5f},{v['hi95']:+.5f}] p<=0 {v['p_le0']:.3f}")

    out = dict(n_tasks=len(df), wall_secs=sec, workers=a.workers, nb=a.nb, base=a.base,
               t_model_mean=float(df.t_model.mean()), t_model_median=float(df.t_model.median()),
               t_fp_mean=float(df.t_fp.mean()), n_rows_mean=float(df.n_rows.mean()),
               summary=summary, boot=boot, rows=wide.to_dict("records"))
    (WORK / a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("saved", WORK / a.out)


if __name__ == "__main__":
    main()
