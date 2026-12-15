"""AN-PAIR step 3: apply the trained pair model to the bench pool and score it on the frozen bench.

Arms (each picks 5 anchors from the query's retrieved pool; the vote weight stays the deployed `modcos**4`):
    cosd    top 5 by modified cosine within the deployed tau >= 0.6 pool   (control; must reproduce 0.25908 / 0.09658)
    pair    top 5 by predicted Tanimoto over the whole pool                 (pre-registered primary)
    paird   top 5 by predicted Tanimoto within the deployed pool            (the control's candidate set)
    pairb   0.5 z(pred) + 0.5 z(modcos) over the whole pool
    pairbd  the same blend within the deployed pool
    orc     top 5 by true Tanimoto to the truth                             (ceiling, never a candidate)

Run: py -3.14 -X utf8 analysis\\deepseek\\an_pair_bench.py --cand an_pair_pool_warm.parquet ^
        --scenario warm --out an_pair_warm.json --workers 4
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analog_bench as ab  # noqa: E402
import an_pair_feats as pf  # noqa: E402

WORK = HERE / "work"
KEEP = 5
POW = 4.0
ARMS = ("pair", "paird", "pairb", "pairbd")
STRICT_ARMS = ("paird", "pairbd")
PRIMARY = "pair"
CONTROL = "cosd"
LEAK = "orc"
REFERENCE = {"warm": 0.25908, "cold": 0.09658}


def _z(v):
    v = np.asarray(v, np.float64)
    sd = float(v.std())
    return (v - float(v.mean())) / (sd if sd > 1e-12 else 1.0)


def pick(arm, feats, truth_tt=None):
    if arm == "cosd":
        s = feats["modcos"]
    elif arm in ("pair", "paird"):
        s = feats["pred"]
    elif arm in ("pairb", "pairbd"):
        s = 0.5 * _z(feats["pred"]) + 0.5 * _z(feats["modcos"])
    elif arm == "orc":
        s = np.asarray(truth_tt, np.float64)
    else:
        raise KeyError(arm)
    return [int(i) for i in np.argsort(-np.asarray(s, np.float64), kind="stable")[:KEEP]]


def job(task):
    t0 = time.time()
    key, truth_row, mass, rows, pool = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window", secs=time.time() - t0)
    ik = ab._W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    pop = np.asarray(ab._W["ls"][lo:hi], np.float64) + np.asarray(ab._W["lp"][lo:hi], np.float64)

    cfg, model = ab._W["cfg"], ab._W["model"]
    p_records = []
    for s in rows[:3]:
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
    t_model = time.time() - t0
    if truth_row not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows, secs=time.time() - t0)
    tidx = keys.index(truth_row)
    rank_pop, n_unique = ab._rank(pop, truth_row, keys)
    rank_model, _ = ab._rank(scores, truth_row, keys)
    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    blend = np.where(finite, (scores - mu) / (sd + 1e-9) + ab.POP_LAM * pop, -np.inf)
    rank_blend, _ = ab._rank(blend, truth_row, keys)
    zm = ab._z(scores, finite)
    ix = np.where(ok)[0]
    sumE = E.sum(1, dtype=np.float64)

    feat_cols = list(pf.FEATS) + ["pred"]
    feats = {c: np.asarray([float(c0[c]) for c0 in pool], np.float64) for c in feat_cols}
    truth_tt = np.full(len(pool), -1.0)
    if pool and truth_row in keys:
        sumT = E[tidx].sum()
        for i, c0 in enumerate(pool):
            mol = Chem.MolFromSmiles(str(c0["smiles"]))
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            fp = gen.GetFingerprintAsNumPy(mol)
            inter = float(fp @ E[tidx])
            truth_tt[i] = inter / (sumT + float(fp.sum()) - inter + 1e-9)

    idx = {a: pick(a, feats) for a in ARMS if a not in STRICT_ARMS}
    strict = np.asarray([float(c0["modcos"]) >= 0.6 - 1e-9 for c0 in pool], bool)
    sub = {c: feats[c][strict] for c in list(feats)}
    for a in STRICT_ARMS:
        idx[a] = [int(strict.nonzero()[0][i]) for i in pick(a, sub)]
    idx[CONTROL] = [int(strict.nonzero()[0][i]) for i in pick("cosd", sub)]
    if pool:
        idx[LEAK] = pick("orc", feats, truth_tt)
    ctrl = idx[CONTROL]
    union = sorted({i for v in idx.values() for i in v})
    keep, arr, svv = [], [], []
    for i in union:
        mol = Chem.MolFromSmiles(str(pool[i]["smiles"]))
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        arr.append(gen.GetFingerprintAsNumPy(mol))
        keep.append(i)
        svv.append(max(0.0, float(feats["modcos"][i]) ** POW))
    A = np.asarray(arr, np.float32) if arr else np.zeros((0, cfg["fp_bits"]), np.float32)
    sv = np.asarray(svv, np.float64)
    col = {i: j for j, i in enumerate(keep)}

    T = np.zeros((len(ix), 0))
    if len(A):
        sumA = A.sum(1, dtype=np.float64)
        inter = E[ix] @ A.T
        T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)

    out = dict(key=key, truth_row=truth_row, n_rows=n_rows, n_unique=n_unique, rank_pop=rank_pop,
               rank_model=rank_model, rank_blend=rank_blend, n_pool=len(pool), t_model=round(t_model, 2))
    tt5_ctl = float(np.mean([truth_tt[i] for i in ctrl])) if pool else float("nan")
    for arm, sel in idx.items():
        cols = [col[i] for i in sel if i in col]
        a = np.zeros(n_rows)
        if cols:
            w = sv[cols]
            a[ix] = (T[:, cols] @ w) / (w.sum() + 1e-9)
        rank, _ = ab._rank(a, truth_row, keys)
        out["rank_" + arm] = rank
        z = ab._z(a, ok)
        for i, lam in enumerate(ab.MODEL_LAMS, 1):
            out[f"rank_m{i}_{arm}"] = ab._rank(np.where(finite, zm + lam * z, -np.inf), truth_row, keys)[0]
        out[f"cos_{arm}"] = float(np.mean([feats["modcos"][i] for i in sel])) if sel else float("nan")
        out[f"jac_{arm}"] = (len(set(sel) & set(ctrl)) / len(set(sel) | set(ctrl))) if (sel or ctrl) else 1.0
        out[f"tt_{arm}"] = float(np.mean([truth_tt[i] for i in sel])) if sel else float("nan")
        out[f"ttmax_{arm}"] = float(np.max([truth_tt[i] for i in sel])) if sel else float("nan")
        out[f"sel_{arm}"] = ",".join(str(pool[i]["libkey"]) for i in sel)
    out["ttmax_pool"] = float(np.max(truth_tt)) if len(pool) else float("nan")
    out["tt5_control"] = tt5_ctl
    out["secs"] = round(time.time() - t0, 2)
    print("done", key, n_rows, len(pool), out["secs"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="an_pair_pool_warm.parquet")
    ap.add_argument("--model", default="an_pair_model.txt")
    ap.add_argument("--scenario", choices=("warm", "cold"), default="warm")
    ap.add_argument("--out", default="an_pair_warm.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import lightgbm as lgb
    model = lgb.Booster(model_file=str(WORK / args.model))
    meta = json.loads((WORK / "an_pair_train.json").read_text(encoding="utf-8"))
    n_iter = int(meta.get("best_iter") or 0)
    print("model", args.model, "best_iter", n_iter, "trees", model.num_trees(), flush=True)
    cand = pd.read_parquet(WORK / args.cand)
    X = cand[list(pf.FEATS)].to_numpy(np.float32)
    cand = cand.assign(pred=model.predict(X, num_iteration=n_iter if n_iter > 0 else None))

    pools = {}
    for r in cand.itertuples(index=False):
        d = {c: float(getattr(r, c)) for c in pf.FEATS}
        d.update(smiles=str(r.smiles), libkey=str(r.libkey), pred=float(r.pred))
        pools.setdefault(str(r.key), []).append(d)
    for v in pools.values():
        v.sort(key=lambda c: -c["modcos"])

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=float(r.precursor_mz),
            adduct=r.adduct, ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)], pools.get(str(r.key), []))
             for r in pop.itertuples(index=False) if str(r.key) in by]
    if args.limit and args.limit < len(tasks):
        rng = np.random.default_rng(0)
        tasks = [tasks[i] for i in rng.choice(len(tasks), args.limit, replace=False)]
    print("tasks", len(tasks), "with pool", sum(1 for t in tasks if t[4]),
          "median pool", int(np.median([len(t[4]) for t in tasks if t[4]] or [0])),
          "scenario", args.scenario, "workers", args.workers, flush=True)

    t0 = time.time()
    with Pool(args.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    wall = time.time() - t0
    df = pd.DataFrame(res)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    base, mrr = ab.metrics(df)
    arms = [CONTROL] + [a for a in ARMS if f"rank_m5_{a}" in df.columns]
    if f"rank_m5_{LEAK}" in df.columns:
        arms.append(LEAK)
    boots = {}
    for a in arms:
        if a == CONTROL:
            continue
        for i in (1, 2, 3, 4, 5):
            c = f"rank_m{i}_{a}"
            if c in df.columns:
                boots[c] = ab.boot(df, c, f"rank_m{i}_{CONTROL}")
        boots[f"rank_{a}"] = ab.boot(df, f"rank_{a}", f"rank_{CONTROL}")
    diag = {}
    for a in arms:
        diag[a] = dict(
            mrr5=float(mrr[f"rank_m5_{a}"]),
            gain=float(0.4 * ab.Q * mrr[f"rank_m5_{a}"]),
            mean_modcos=float(df[f"cos_{a}"].mean()),
            jaccard_vs_control=float(df[f"jac_{a}"].mean()),
            mean_tt=float(df[f"tt_{a}"].mean()),
            mean_ttmax=float(df[f"ttmax_{a}"].mean()),
            changed=float((df[f"jac_{a}"] < 1.0).mean()))
    head = dict(ttmax_pool=float(df["ttmax_pool"].mean()), tt5_control=float(df["tt5_control"].mean()),
                delta=float((df["ttmax_pool"] - df["tt5_control"]).mean()),
                oracle_mrr5=float(mrr.get("rank_m5_orc", float("nan"))))
    control = float(mrr[f"rank_m5_{CONTROL}"])
    ref = REFERENCE.get(args.scenario)
    payload = dict(n_tasks=int(len(df)), wall_secs=wall, workers=args.workers, cand=args.cand,
                   model=args.model, scenario=args.scenario, arms=arms, primary=PRIMARY,
                   control=CONTROL, metrics=base, mrr5_merge=mrr, boot=boots, diag=diag, headroom=head,
                   control_mrr5=control, reference=ref,
                   control_matches_reference=(ref is not None and abs(control - ref) < 5e-4),
                   model_lams=list(ab.MODEL_LAMS), rows=res)
    (WORK / args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    print(f"\nwall {wall:.1f} s -> {WORK / args.out}")
    print(f"control rank_m5_{CONTROL} {control:.5f}  reference {ref}  "
          f"{'MATCH' if payload['control_matches_reference'] else 'MISMATCH'}")
    print(f"{'arm':8s} {'mrr5':>8s} {'gain':>8s} {'meanCos':>8s} {'jac':>5s} {'chg':>5s} "
          f"{'meanTT':>7s} {'d-mrr5':>8s} {'95% CI':>19s}")
    for a in arms:
        d = diag[a]
        b = boots.get(f"rank_m5_{a}")
        ci = f"[{b['lo95']:+.4f},{b['hi95']:+.4f}]" if b else "-"
        print(f"{a:8s} {d['mrr5']:8.5f} {d['gain']:8.5f} {d['mean_modcos']:8.3f} "
              f"{d['jaccard_vs_control']:5.2f} {d['changed']:5.2f} {d['mean_tt']:7.3f} "
              f"{(b['mean'] if b else 0.0):+8.5f} {ci:>19s}")
    print(f"headroom: pool best Tanimoto {head['ttmax_pool']:.3f} vs selected {head['tt5_control']:.3f} "
          f"(+{head['delta']:.3f}); oracle mrr5 {head['oracle_mrr5']:.5f}")


if __name__ == "__main__":
    main()
