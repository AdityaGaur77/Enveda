"""AN-STACKAUDIT: common SIM bench for the shipped analog cell, the pick5 selector and the hedge.

307 v66-SIM molecules with their real final-25 list. Per molecule, exactly the an_hedge_b_dump
path (5 anchors from an_slots_nb_warm.parquet, amax = max_j modcos_j**4 * Tanimoto over the
+/-10 ppm PubChem tier), then the an_full "pool-25" neural stage on the top-25 vote rows with the
public sanpier bundle, and four arms on one list:

  shipped  top-5 by amax, merged at output ranks 2,4,6,8,10
  pick5    top-5 by z(model) + z(amax) inside the top-25 vote pool, same merge
  hedge    shipped list + _hedge_swap(tau .55, delta .50)
  stack    pick5 list + _hedge_swap

Truth identity = f47 canonicalize_smiles_to_ik14 (the frozen competition metric key), the same
identity an_hedge_b_dump used. Writes only analysis/deepseek/work/an_stack_sim.json.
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
W = ROOT / "analysis/deepseek/work"
POS = (2, 4, 6, 8, 10)
T0 = time.time()

sys.path.insert(0, str(ROOT / "analysis/deepseek"))
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

_METRIC = {}


def metric(smi):
    if smi not in _METRIC:
        _METRIC[smi] = canonicalize_smiles_to_ik14(smi)
    return _METRIC[smi]


def _init():
    import analog_bench as ab
    ab._init()
    print("worker up", flush=True)


def _canon(Chem, smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    return m, Chem.MolToSmiles(m)


def _merge(base, new, positions=POS):
    """an_hedge_b_dump.merge, raw-SMILES dedupe, 25 cap. Returns (smis, kinds)."""
    out, bi, ni = [], 0, 0
    pset = {p: j for j, p in enumerate(positions[:len(new)])}
    for rank in range(1, 25 + len(new) + 1):
        if rank in pset:
            out.append(("new", ni)); ni += 1
        elif bi < len(base):
            out.append(("base", bi)); bi += 1
        if len(out) >= 25 and ni >= len(new) and bi >= len(base):
            break
    seen, smis, kinds = set(), [], []
    for kind, idx in out:
        smi = new[idx] if kind == "new" else base[idx]
        if smi in seen:
            continue
        seen.add(smi); smis.append(smi); kinds.append(kind)
    return smis[:25], kinds[:25]


def _hedge(merged):
    """an_hedge_cell._hedge_swap, verbatim behaviour (tau .55, delta .50)."""
    try:
        import analog_bench as ab
        from rdkit import Chem, DataStructs
        if len(merged) < 3:
            return merged

        def fp(s):
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            return ab._W["gen"].GetFingerprint(m)

        f0, f1 = fp(merged[0]), fp(merged[1])
        if f0 is None or f1 is None:
            return merged
        if DataStructs.TanimotoSimilarity(f0, f1) < 0.55:
            return merged
        for j in range(2, min(10, len(merged))):
            fj = fp(merged[j])
            if fj is not None and DataStructs.TanimotoSimilarity(f0, fj) < 0.50:
                out = list(merged)
                out[1], out[j] = out[j], out[1]
                return out
        return merged
    except Exception:
        return merged


def _r25(smis, tm):
    for i, s in enumerate(smis, 1):
        if metric(s) == tm:
            return i
    return 0


def _tan12(smis):
    import analog_bench as ab
    from rdkit import Chem, DataStructs
    a = Chem.MolFromSmiles(smis[0]); b = Chem.MolFromSmiles(smis[1])
    if a is None or b is None:
        return 0.0
    Chem.RemoveStereochemistry(a); Chem.RemoveStereochemistry(b)
    return float(DataStructs.TanimotoSimilarity(ab._W["gen"].GetFingerprint(a),
                                                ab._W["gen"].GetFingerprint(b)))


def job(task):
    from rdkit import DataStructs
    import analog_bench as ab
    mid, base, spectra, anchors, tm = task
    t0 = time.time()
    torch, cfg, model = ab._W["torch"], ab._W["cfg"], ab._W["model"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]

    sign = -1.00728 if str(anchors[0][2]).endswith("+") else 1.00728
    neutral = float(anchors[0][3]) + sign
    lo, hi, smis = ab._window(neutral)
    if not smis:
        return dict(mid=mid, error="empty window")

    afps = []
    for w, smi, _qadduct, _qprec in anchors:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        afps.append((float(w), gen.GetFingerprint(m)))
    best = {}
    for smi in smis:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        canon = Chem.MolToSmiles(m)
        if canon in best:
            continue
        f = gen.GetFingerprint(m)
        best[canon] = (max(w * DataStructs.TanimotoSimilarity(f, a) for w, a in afps), smi)
    if not best:
        return dict(mid=mid, error="no candidates")
    order = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    cand = [(float(v[0]), v[1], k) for k, v in order]       # (amax score, smi, canon), sorted

    bcanon = set()
    for x in base:
        m, c = _canon(Chem, x)
        if c is not None:
            bcanon.add(c)

    def pick5(ranked):
        out, seen = [], set()
        for _, smi, canon in ranked:
            if len(out) >= 5:
                break
            if canon in bcanon or canon in seen:
                continue
            seen.add(canon); out.append(smi)
        return out

    new_ship = pick5(cand)
    ship, _ = _merge(base, new_ship)
    ship_rank = _r25(ship, tm)

    # ---- neural score on the top-25 vote pool
    pool = cand[:25]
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
            tt = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            zq_, pq_ = model.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long())
            zs.append(zq_); ps.append(pq_)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)
    fps, amax = [], []
    for score, smi, canon in pool:
        m, _ = _canon(Chem, smi)
        fps.append(gen.GetFingerprintAsNumPy(m))
        amax.append(score)
    fps = np.asarray(fps, np.float32)
    with torch.inference_mode():
        fp_t = torch.as_tensor(fps)
        ms = (model.encode_molecules(fp_t) @ zq) / cfg["temperature"]
        ms = ms + cfg["fp_score_weight"] * (fp_t @ pq) / cfg["fp_bits"]
        ms = ms.cpu().numpy().astype(np.float64)

    def z(v):
        v = np.asarray(v, np.float64)
        return (v - v.mean()) / (v.std() + 1e-9)

    fused = z(ms) + z(np.asarray(amax, np.float64))
    pf = sorted([(float(fused[i]), pool[i][1], pool[i][2]) for i in range(len(pool))],
                key=lambda t: (-t[0], t[2]))
    new_pick = pick5(pf)
    pickm, _ = _merge(base, new_pick)
    pick_rank = _r25(pickm, tm)

    hedge = _hedge(ship)
    hedge_rank = _r25(hedge, tm)
    stack = _hedge(pickm)
    stack_rank = _r25(stack, tm)

    return dict(mid=mid, error="", n_rows=len(smis), n_anchor=len(anchors),
                base_rank=_r25(base, tm), ship=ship_rank, pick5=pick_rank,
                hedge=hedge_rank, stack=stack_rank, n_new=len(new_ship),
                new_overlap=len(set(map(metric, new_ship)) & set(map(metric, new_pick))),
                tan12=_tan12(ship), secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="an_slots_nb_warm.parquet")
    ap.add_argument("--out", default="an_stack_sim.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    st["metric"] = st.smiles.map(metric)
    truth = {m: v for m, v in st.drop_duplicates("mid").set_index("mid").metric.items() if isinstance(v, str)}

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    base = {}
    for mid, g in rk.groupby("mid"):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base[str(mid)] = [str(s) for s in g.smiles]

    sp = pd.concat([pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(str(r.molecule_id), []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

    nb = pd.read_parquet(W / a.nb).sort_values(["key", "prank"])
    anc = {}
    for r in nb.itertuples(index=False):
        anc.setdefault(str(r.key), []).append((float(r.modcos) ** 4, str(r.smiles), str(r.qadduct),
                                               float(r.qprec)))

    keys = [k for k in base if k in truth and k in anc and k in by]
    if a.limit:
        keys = keys[:a.limit]
    tasks = [(k, base[k], by[k], anc[k], truth[k]) for k in keys]
    print("tasks", len(tasks), "workers", a.workers, flush=True)

    with Pool(a.workers, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)

    def mrr25(col):
        r = df[col].astype(float).values
        return float(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0.0).mean())

    print("\nrows", len(df), "errors", int((df.error != "").sum()), "wall", round(time.time() - T0, 1))
    for c in ("base_rank", "ship", "pick5", "hedge", "stack"):
        print(f"  {c:10s} MRR@25 {mrr25(c):.5f}  top1 {(df[c] == 1).mean():.4f}")
    print("  mean n_new", round(float(df.n_new.mean()), 2),
          "mean overlap ship/pick5", round(float(df.new_overlap.mean()), 2))
    print("  hedge fired", int((df.hedge != df.ship).sum()),
          "| stack != pick5", int((df.stack != df.pick5).sum()))
    out = dict(n=len(df), wall_secs=round(time.time() - T0, 1), nb=a.nb, workers=a.workers,
               metrics={c: mrr25(c) for c in ("base_rank", "ship", "pick5", "hedge", "stack")},
               rows=df.to_dict("records"))
    (W / a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", W / a.out)


if __name__ == "__main__":
    main()
