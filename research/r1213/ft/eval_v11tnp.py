"""Leak-free price of a V11-TNP checkpoint (research/r1213/ft) on r5 clean (116, external, not in train) + r8 (104 timsTOF,
held out of every best_validation checkpoint). Lists = the exact candidate samples already scored in analysis/deepseek/work
(r5_scores_300/1000.pkl, r8_tims_scores_300.pkl); list order = a_lists.py (neural z-sum .48/.22/.16/.14 + .25 z(pop), top 25).

LEAK WARNING (checked 12-11 on a full rebuild of jnliang's split, counts match theirs exactly: 268,092 cv-train mols):
103 of the 104 r8 molecules are IN jnliang's cv_train_mask and none is in TimNP-CV-500 (r8 came from a mini rebuild).
So every published V-model (best_validation too) trained on r8. Judge on the r5 rows (and pick.json's TimNP report half);
r8 rows are shown only as a leaky same-direction check.
Leak rules: r8 compares published best_validation_v11 (bv) vs new cv-arm ckpt (cvt) only (final ckpts trained on r8 molecules).
r5 also compares the e160 2-seed blend 0.6*bv+0.4*final vs 0.6*cvt+0.4*fnt (fnt = new full-arm ckpt, if given).

Step 1 rescoring (V11 only, same inference as analysis/deepseek/r8_score.py, cached):
  python research/r1213/ft/eval_v11tnp.py --cv path/best_validation_v11tnp.pt [--full path/final_v11tnp.pt] --tag tnp1
Prints + writes research/r1213/ft/eval_<tag>.json:
  A standalone V11 truth MRR@25 (pool-wide within list)       B fused: V11 slot replaced (score-jitter control)
  C fused: V11-TNP weight sweep (picked on fit half)          D rank-1 swap gates on the pipeline top 25 (random-swap control)
All arms: md5(qk) halves, fit = 0 / test = 1; units = sum of RR change over lists.
"""
import argparse, hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R / "analysis/deepseek"))
WORK = R / "analysis/deepseek/work"
V11D = R / "ext/jnliang__casmi26-scorer-v11-isomercross"
CK = {}


def _init(threads, ckpts):
    os.environ["R8_SKIP"] = "v10,v9"
    import r8_score as S
    S._init(threads)  # loads kits + published models; we only use its modules and _spec_rows
    torch, k11 = S._W["torch"], S._W["k11"]
    for name, p in ckpts.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        n = k11.V11MultiSpecIsomerCrossPhys(ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
        CK[name] = n
    CK["_S"] = S


def score(task):
    qk, keys, cs, rows = task
    S = CK["_S"]; W = S._W; torch, k6, mk, k11 = W["torch"], W["k6"], W["mk"], W["k11"]
    K = len(cs)
    gb = k6.collate_graphs([k6.smiles_to_graph(s, max_atoms=96) for s in cs], torch.device("cpu"))
    spec = S._spec_rows(rows)
    out = dict(qk=qk)
    if not spec:
        return out
    aids = [s[4] for s in spec]; pols = [s[5] for s in spec]; ces = [s[6] for s in spec]
    sele = k11.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
    sps = [(spec[i][0], spec[i][1], spec[i][2], spec[i][4], spec[i][5], spec[i][6], spec[i][7], 1.0) for i in sele]
    pk = k11.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
    mpl = max(int(pk["pk_valid"].sum()), 1)
    sb = {kk: torch.from_numpy(v[:mpl]).unsqueeze(0) for kk, v in pk.items()}
    frags = []
    for s in cs:
        fi = mk.enumerate_cleavage_v2(s, return_masks=True)
        if fi is not None and len(fi["mass"]) > 191:
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=191, return_masks=True)
        frags.append(k11.build_v11_frag_arrays(fi, max_atoms=96, max_frags=192))
    mf = max(max(f[4] for f in frags), 1)
    mr = torch.zeros((K, mf, 96)); fm = torch.zeros((K, mf)); fc = torch.zeros((K, mf))
    fd = torch.zeros((K, mf), dtype=torch.uint8); fv = torch.zeros((K, mf), dtype=torch.bool)
    for ci, (A, B, C, D, fn) in enumerate(frags):
        if fn > 0:
            mr[ci, :fn] = torch.from_numpy(A); fm[ci, :fn] = torch.from_numpy(B)
            fc[ci, :fn] = torch.from_numpy(C); fd[ci, :fn] = torch.from_numpy(D); fv[ci, :fn] = True
    for name, net in CK.items():
        if name.startswith("_"):
            continue
        with torch.inference_mode():
            lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
        out[name] = lg[0].float().numpy()
    return out


def lists():
    """(bench, row, spectra rows) exactly as research/r1212/a_lists.py picks them."""
    clean = set(pd.read_parquet(WORK / "r5_clean150.parquet").key)
    L = {r["qk"]: ("r5", r) for r in pd.read_pickle(WORK / "r5_scores_300.pkl")["rows"] if r["qk"] in clean}
    L.update({r["qk"]: ("r5", r) for r in pd.read_pickle(WORK / "r5_scores_1000.pkl")["rows"] if r["qk"] in clean})
    L.update({r["qk"]: ("r8", r) for r in pd.read_pickle(WORK / "r8_tims_scores_300.pkl")["rows"]})
    sp = {}
    for f in ("r5_spectra.parquet", "r8_tims_spectra.parquet"):
        for k, g in pd.read_parquet(WORK / f).groupby("key"):
            sp[k] = g.to_dict("records")[:3]  # r8_score.py used the first 3 spectra
    return {qk: (b, r, sp.get(qk)) for qk, (b, r) in L.items() if len(r["keys"]) >= 2}


def fz(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def rr25(rank):
    return 1.0 / rank if 1 <= rank <= 25 else 0.0


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def boot(d, n=2000, seed=1):
    d = np.asarray(d, float); g = np.random.default_rng(seed)
    b = np.array([d[g.integers(0, len(d), len(d))].sum() for _ in range(n)])
    return [round(float(np.quantile(b, .025)), 2), round(float(np.quantile(b, .975)), 2)]


def analyze(L, SC, has_full):
    WT = dict(v10=.48, v9=.22, cp=.16)
    pop = {}
    for f, kc in (("r5_pool_cands2_all.parquet", "skey"), ("r5_pool_cands_tims.parquet", "ck")):
        p = pd.read_parquet(WORK / f, columns=["qk", kc, "pop"])
        pop.update({(a, b): c for a, b, c in zip(p.qk, p[kc], p["pop"])})
    Q = []
    for qk, (bench, r, _) in L.items():
        s = SC.get(qk)
        if s is None or "bv" not in s:
            continue
        keys = r["keys"]; n = len(keys)
        old = s["bv"]; new = s["cvt"]
        if bench == "r5":  # e160 2-seed blend (final ckpts are clean on r5: its truths are not in train)
            old = 0.6 * s["bv"] + 0.4 * s["fn"]
            new = 0.6 * s["cvt"] + 0.4 * (s["fnt"] if has_full else s["fn"])
        Z = {k: fz(r[k]) for k in WT if np.isfinite(np.asarray(r[k], float)).any()}
        pv = np.array([pop.get((qk, k), np.nan) for k in keys], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0)
        ti = keys.index(qk) if qk in keys else -1
        Q.append(dict(qk=qk, bench=bench, h=half(qk), n=n, ti=ti, Z=Z, zo=fz(old), zn=fz(new), zp=fz(pv),
                      old_raw=np.asarray(r["v11"], float)))
    rep = dict(n_lists=len(Q), n_truth_in=sum(q["ti"] >= 0 for q in Q), by_bench={b: sum(q["bench"] == b for q in Q) for b in ("r5", "r8")})

    # parity: our rescoring of the published blend vs the stored v11 column (r5 lists = same 2-seed blend)
    pr = [np.corrcoef(0.6 * SC[q["qk"]]["bv"] + 0.4 * SC[q["qk"]]["fn"], q["old_raw"])[0, 1] for q in Q if q["bench"] == "r5"]
    rep["parity_r5_corr_min_median"] = [round(float(np.min(pr)), 4), round(float(np.median(pr)), 4)] if pr else None

    def base(q, v11z, w11=.14):
        ws = {k: WT[k] for k in q["Z"]}; ws["v11"] = w11
        tot = sum(ws.values())
        nn = (sum(WT[k] * q["Z"][k] for k in q["Z"]) + w11 * v11z) / tot
        return nn + 0.25 * q["zp"]

    def rank_of(score, ti):
        return int((score > score[ti]).sum()) + 1 if ti >= 0 else 10 ** 9

    def table(gain_by_q):
        out = {}
        for nm, sel in (("all", lambda q: True), ("fit", lambda q: q["h"] == 0), ("test", lambda q: q["h"] == 1),
                        ("r5", lambda q: q["bench"] == "r5"), ("r8", lambda q: q["bench"] == "r8")):
            d = [g for q, g in zip(Q, gain_by_q) if sel(q)]
            out[nm] = dict(n=len(d), units=round(float(np.sum(d)), 2), ci95=boot(d))
        return out

    # A standalone V11 (pool-wide in-list rank of the truth)
    A = [rr25(rank_of(q["zn"], q["ti"])) - rr25(rank_of(q["zo"], q["ti"])) for q in Q]
    rep["A_standalone"] = dict(table=table(A),
                               mrr_old={b: round(float(np.mean([rr25(rank_of(q["zo"], q["ti"])) for q in Q if q["bench"] == b])), 4) for b in ("r5", "r8")},
                               mrr_new={b: round(float(np.mean([rr25(rank_of(q["zn"], q["ti"])) for q in Q if q["bench"] == b])), 4) for b in ("r5", "r8")})

    # B fused, V11 slot replaced; control = score jitter on the old base (lambda picked on fit half)
    Bg = [rr25(rank_of(base(q, q["zn"]), q["ti"])) - rr25(rank_of(base(q, q["zo"]), q["ti"])) for q in Q]
    rng = np.random.default_rng(7)
    lam_grid = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    def jit(lam, hsel, draws):
        res = []
        for _ in range(draws):
            g = 0.0
            for q in Q:
                if q["h"] != hsel:
                    continue
                b0 = base(q, q["zo"]); g += rr25(rank_of(b0 + lam * rng.standard_normal(len(b0)), q["ti"])) - rr25(rank_of(b0, q["ti"]))
            res.append(g)
        return np.array(res)
    lam = max(lam_grid, key=lambda l: jit(l, 0, 30).mean())
    jt = jit(lam, 1, 200)
    rep["B_replace"] = dict(table=table(Bg), jitter_test=dict(lam=lam, mean=round(float(jt.mean()), 2), p95=round(float(np.quantile(jt, .95)), 2)))

    # C weight sweep of the new V11 (fit-picked)
    C = {}
    for w in (0.14, 0.25, 0.40, 0.60):
        g = [rr25(rank_of(base(q, q["zn"], w), q["ti"])) - rr25(rank_of(base(q, q["zo"]), q["ti"])) for q in Q]
        C[str(w)] = table(g)
    wbest = max(C, key=lambda w: C[w]["fit"]["units"])
    rep["C_weight"] = dict(pick=wbest, test_at_pick=C[wbest]["test"], all=C)

    # D rank-1 swap gates on the pipeline top 25 (old base order); voters prefer rank 2 over rank 1
    D = {}
    for q in Q:
        b0 = base(q, q["zo"]); o = np.argsort(-b0, kind="stable")[:25]
        q["i1"], q["i2"] = int(o[0]), int(o[1])
        q["t25"] = int(np.where(o == q["ti"])[0][0]) + 1 if q["ti"] >= 0 and q["ti"] in o else 0
    def pref(q, v):
        z = q["Z"].get(v) if v in q["Z"] else (q["zo"] if v == "v11" else q["zn"] if v == "v11t" else None)
        return None if z is None else z[q["i2"]] > z[q["i1"]]
    def gate(voters, margin=None):
        def f(q):
            ps = [pref(q, v) for v in voters]; ps = [p for p in ps if p is not None]
            ok = len(ps) >= 2 and all(ps)
            if margin is not None:
                ok = ok and (q["zn"][q["i2"]] - q["zn"][q["i1"]] >= margin)
            return ok
        return f
    def swap_gain(q):
        return 0.5 if q["t25"] == 2 else (-0.5 if q["t25"] == 1 else 0.0)
    def price(f):
        fires = [q for q in Q if f(q)]
        g = [swap_gain(q) if f(q) else 0.0 for q in Q]
        ctrl = np.array([sum(swap_gain(Q[i]) for i in np.random.default_rng(s).choice(len(Q), len(fires), replace=False))
                         for s in range(2000)]) if fires else np.zeros(1)
        rt = dict(fires=len(fires), rescue=sum(q["t25"] == 2 for q in fires), broke=sum(q["t25"] == 1 for q in fires),
                  ctrl_mean=round(float(ctrl.mean()), 2), ctrl_p95=round(float(np.quantile(ctrl, .95)), 2))
        rt.update(table(g)); return rt
    D["D0_old_4of4"] = price(gate(("v10", "v9", "cp", "v11")))
    D["D1_replace_4of4"] = price(gate(("v10", "v9", "cp", "v11t")))
    D["D2_5th_voter"] = price(gate(("v10", "v9", "cp", "v11", "v11t")))
    mg = {m: price(gate(("cp", "v11t"), m)) for m in (0.5, 1.0, 1.5, 2.0)}
    mbest = max(mg, key=lambda m: mg[m]["fit"]["units"])
    D["D3_v11t_led"] = dict(pick_margin=mbest, at_pick=mg[mbest], all={str(k): v for k, v in mg.items()})
    rep["D_swap"] = D
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True)
    ap.add_argument("--full", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    L = lists()
    if a.limit:
        L = dict(list(L.items())[:a.limit])
    ck = dict(bv=V11D / "best_validation_v11_isomercross.pt", fn=V11D / "final_v11_isomercross.pt", cvt=Path(a.cv))
    if a.full:
        ck["fnt"] = Path(a.full)
    cache = WORK / f"ft1213/rescore_{a.tag}.pkl"
    SC = pd.read_pickle(cache) if cache.exists() else {}
    todo = [(qk, r["keys"], r["smiles"], sp) for qk, (b, r, sp) in L.items() if qk not in SC and sp]
    print(f"lists {len(L)}, cached {len(SC)}, to score {len(todo)}", flush=True)
    if todo:
        t0 = time.time()
        with Pool(a.workers, initializer=_init, initargs=(a.threads, ck)) as P:
            for i, o in enumerate(P.imap_unordered(score, todo, chunksize=1)):
                SC[o["qk"]] = o
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    pd.to_pickle(SC, cache); print(f"  {i+1}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    rep = analyze(L, SC, bool(a.full))
    rep["r8_note"] = "LEAKY: 103/104 r8 mols are in jnliang cv_train (published bv trained on them); judge on r5 rows"
    rep.update(tag=a.tag, ckpts={k: str(v) for k, v in ck.items()})
    out = Path(__file__).resolve().parent / f"eval_{a.tag}.json"
    out.write_text(json.dumps(rep, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print(json.dumps(rep, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))[:6000])
    print("wrote", out)


if __name__ == "__main__":
    main()
