"""BR_SIG pricing stage 2 — the r2b (arm-b) context on the non-example lists.

Baseline list per query = the arm-b 6-scorer fused ranking over the fused4 top-25:
  covered (>=1 ICE/GL sim)  : .25 z_ice + .25 z_gl + .22 z_v10 + .10 z_v9 + .10 z_cp + .08 z_v11
  one-of (only ICE or GL)   : .34/.26 + .14/.14/.12 (V10/V9/CP/V11)
  blind (no ICE/GL row)     : .48/.22/.16/.14  (arm-a context; new sim signals cannot fire there)
Challenger = baseline rank 2 (the arm-b rule). Gates priced with brsig_price.price (fires/resc/brk/units,
placement jitter 2000 draws mean+p95, md5 halves, bootstrap CI).

Gate families (S1 sim agreement, S2 fragment coverage, S3 CE ladder) against the N44 reference:
  REF_N44      4/4 neural z-prefer rank 2
  REF_N44_F    REF_N44 AND fused margin > 0          (the exact r2b/r2d rule minus cap/guard)
  S1_*         sim z-agreement gates (all/any available sims prefer rank 2), with and without N44
  S2_*         fragment-explanation coverage margin gates (threshold fit on md5 half A)
  S3_*         CE-ladder margin gates (r8 only; 20 vs 60 eV), with and without N44
  VETO/EXP     which REF fires the sims would drop / add (W/L per list)
Score-noise jitter control (SKILL_RULE): N(0,sigma) on the gate's decision value, sigma grid fit-selected
on half A, 100+ draws, evaluated on half B; placement jitter as in r3_rule.py.
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
from brsig_price import Bench, price, n44_votes, W  # noqa: E402

MODELS = ["v10", "v9", "cp", "v11"]
LAM6 = dict(ice=0.25, gl=0.25, v10=0.22, v9=0.10, cp=0.10, v11=0.08)
LAM5 = dict(ice=0.34, gl=0.26, v10=0.14, v9=0.14, cp=0.12, v11=0.00)
LAMA = dict(ice=0.0, gl=0.0, v10=0.48, v9=0.22, cp=0.16, v11=0.14)


def z25(vals):
    a = np.asarray(vals, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.where(ok, 0.0, np.nan)
    mu, sd = a[ok].mean(), a[ok].std()
    if sd < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return np.where(ok, (a - mu) / sd, np.nan)


def build_context(B, FI, FG, mode="six"):
    """Per row: the swap-context baseline over L[:25], sims, coverages, ladder pieces, votes.

    mode "six"   = the arm-b 6-scorer fused (ICE/GL + 4 neural) over the fused4 top-25.
    mode "sangl" = z(sanpier) + 1.0*z(gl) over the scored prefix (the an_swap / r5_swapbench composite
                   that the sb template validated on non-example data) -- a different model family, so
                   the 4 neural votes can disagree with the leader the way they do on the board.
    """
    ctx = []
    for r in B.rows:
        n25 = min(25, r["n"])
        base_order = r["order"][:n25]
        # dedupe by smiles like the swap cell (dict.fromkeys(L0[:25])): a duplicated SMILES must never
        # become a lead/chal pair (the board list is duplicate-free)
        seen = set()
        keep = []
        for i in base_order:
            s = r["smis"][i]
            if s not in seen:
                seen.add(s)
                keep.append(i)
        win = np.array(keep, dtype=int)          # the e160-style top-25 window (candidate set)
        n25 = len(win)
        # raw GL sims aligned to `win` (needed BEFORE re-ordering for the sangl composite)
        gl_raw = [FG.get(r["qk"], {}).get(r["smis"][i], {}).get("gl") for i in win]
        if mode == "sangl":
            # re-rank INSIDE the window by z(sanpier) + 1.0*z(gl) (an_swap semantics: missing -> 0)
            zg = np.array([x if x is not None else np.nan for x in gl_raw], float)
            zs = r["Zsan"][win]
            comp = np.nan_to_num(zs, nan=0.0) + np.nan_to_num(np.where(np.isfinite(zg), zg, 0.0), nan=0.0)
            win = win[np.argsort(-comp, kind="stable")]
        order = win
        L = list(range(n25))
        smis = [r["smis"][i] for i in order]
        keys = [r["keys"][i] for i in order]
        fi = [FI.get(r["qk"], {}).get(s, {}).get("ice") for s in smis]
        fg = [FG.get(r["qk"], {}).get(s, {}).get("gl") for s in smis]
        ci_ = [FI.get(r["qk"], {}).get(s, {}).get("ice_cov") for s in smis]
        cg_ = [FG.get(r["qk"], {}).get(s, {}).get("gl_cov") for s in smis]
        cic = [FI.get(r["qk"], {}).get(s, {}).get("ice_covc") for s in smis]
        cgc = [FG.get(r["qk"], {}).get(s, {}).get("gl_covc") for s in smis]
        ice_ce = [FI.get(r["qk"], {}).get(s, {}).get("ice_ce", {}) for s in smis]
        gl_ce = [FG.get(r["qk"], {}).get(s, {}).get("gl_ce", {}) for s in smis]
        ice_covce = [FI.get(r["qk"], {}).get(s, {}).get("ice_cov_ce", {}) for s in smis]
        gl_covce = [FG.get(r["qk"], {}).get(s, {}).get("gl_cov_ce", {}) for s in smis]
        has_i = any(np.isfinite(x) for x in fi if x is not None)
        has_g = any(np.isfinite(x) for x in fg if x is not None)
        Zn = {m: z25(np.asarray(r["Z"][m])[order]) for m in MODELS}
        Zi = z25(np.array([x if x is not None else np.nan for x in fi]))
        Zg = z25(np.array([x if x is not None else np.nan for x in fg]))
        if has_i and has_g:
            lam = LAM6
        elif has_i or has_g:
            lam = dict(LAM5)
            if has_g:
                lam["gl"], lam["ice"] = LAM5["ice"], LAM5["gl"]
        else:
            lam = LAMA
        Zall = dict(ice=Zi, gl=Zg, **Zn)
        base = np.zeros(n25)
        ok_any = np.zeros(n25, bool)
        for m, lm in lam.items():
            if lm == 0:
                continue
            z = Zall[m]
            ok = np.isfinite(z)
            ok_any |= ok
            base += lm * np.where(ok, z, 0.0)
        base = np.where(ok_any, base, np.nan)
        o6 = np.argsort(-np.nan_to_num(base, nan=-1e9), kind="stable")
        # truth position within the (possibly re-ordered) list
        ti = keys.index(r["truth"]) if (r["truth_in"] and r["truth"] in keys) else None
        if mode == "sangl":
            # the composite itself defines the list: leader = sangl rank 1, challenger = sangl rank 2
            lead6, chal6 = 0, (1 if n25 > 1 else None)
            trank6 = (ti + 1) if ti is not None else None
        else:
            lead6, chal6 = int(o6[0]), (int(o6[1]) if n25 > 1 else None)
            trank6 = (int(np.where(o6 == ti)[0][0]) + 1) if ti is not None else None
        # fused margin (board semantics: unscored -> 0)
        def fused_margin(c):
            s = 0.0
            for m, lm in lam.items():
                if lm == 0:
                    continue
                zc, zl = Zall[m][c], Zall[m][lead6]
                s += lm * ((zc if np.isfinite(zc) else 0.0) - (zl if np.isfinite(zl) else 0.0))
            return s
        votes = None
        if chal6 is not None:
            v = 0
            for m in MODELS:
                zl, zc = Zn[m][lead6], Zn[m][chal6]
                if not (np.isfinite(zl) and np.isfinite(zc)):
                    v = None
                    break
                v += int(zc > zl)
            votes = v
        ctx.append(dict(
            qk=r["qk"], set=r["set"], half=r["half"], n25=n25, smis=smis, keys=keys, order=order,
            truth_in=r["truth_in"], trank=r["trank"], trank6=trank6,
            covered=bool(has_i or has_g), has_ice=bool(has_i), has_gl=bool(has_g),
            lead6=lead6, chal6=chal6, votes=votes, base=base, o6=o6,
            fi=fi, fg=fg, ci=ci_, cg=cg_, cic=cic, cgc=cgc,
            ice_ce=ice_ce, gl_ce=gl_ce, ice_covce=ice_covce, gl_covce=gl_covce,
            fused_margin=(fused_margin(chal6) if chal6 is not None else None),
        ))
    return ctx


def gate_prices(name, C, fire_fn, pop=None, n_jit=2000, verbose=True):
    """Price a gate defined on ctx rows; truth ranks under the arm-b baseline (trank6)."""
    elig = np.array([c["covered"] and c["chal6"] is not None and c["n25"] > 1 for c in C])
    if pop is not None:
        elig &= np.asarray(pop, bool)
    fired = np.array([bool(fire_fn(c)) for c in C]) & elig
    tr = [c["trank6"] for c in C]
    dv = np.zeros(len(C))
    resc = brk = 0
    for i, f in enumerate(fired):
        if not f or tr[i] is None:
            continue
        if tr[i] == 1:
            dv[i] = 1.0 / 2 - 1.0
            brk += 1
        elif tr[i] == 2:
            dv[i] = 1.0 - 1.0 / 2
            resc += 1
    idx = np.where(elig)[0]
    rng = np.random.default_rng(0)
    k = int(fired.sum())
    jit = []
    if k and len(idx):
        for _ in range(n_jit):
            f2 = np.zeros(len(C), bool)
            f2[rng.choice(idx, k, replace=False)] = True
            j = np.zeros(len(C))
            for i in np.where(f2)[0]:
                if tr[i] == 1:
                    j[i] = -0.5
                elif tr[i] == 2:
                    j[i] = +0.5
            jit.append(j.sum())
    halves = {}
    for h in ("fit", "test"):
        m = elig & np.array([c["half"] == h for c in C])
        j = dv.copy()
        j[~(fired & m)] = 0.0
        rc = int(sum(1 for i in np.where(fired & m)[0] if tr[i] == 2))
        bk = int(sum(1 for i in np.where(fired & m)[0] if tr[i] == 1))
        halves[h] = dict(fires=int((fired & m).sum()), resc=rc, brk=bk, net=float(j.sum()))
    out = dict(name=name, pop=int(elig.sum()), fires=k, resc=resc, brk=brk, net=float(dv.sum()),
               jit_mean=float(np.mean(jit)) if jit else 0.0, jit_p95=float(np.quantile(jit, 0.95)) if jit else 0.0,
               halves=halves)
    if verbose:
        print("%-42s pop %4d fires %3d resc %3d brk %3d net %+.2f  jit %+.2f/p95 %+.2f  fit %+.2f test %+.2f" % (
            name, out["pop"], k, resc, brk, out["net"], out["jit_mean"], out["jit_p95"],
            halves["fit"]["net"], halves["test"]["net"]))
    return out


def noise_jitter(name, C, val_fn, base_fn, grid=(0.02, 0.05, 0.1, 0.2), reps=100, seed=7):
    """SKILL_RULE score-noise control for a continuous gate: N(0,sigma) on the gate's decision value,
    sigma fit-selected on the md5 fit half (mean net over draws), then evaluated on the test half.
    base_fn(c) -> bool is the clean gate; val_fn(c) -> float the decision value (None = no fire)."""
    elig = np.array([c["covered"] and c["chal6"] is not None and c["n25"] > 1 for c in C])
    tr = [c["trank6"] for c in C]
    half = [c["half"] for c in C]

    def net_for(vals, mask):
        j = 0.0
        for i in np.where(mask)[0]:
            if vals[i] is None or not elig[i]:
                continue
            fire = vals[i] > 0
            if fire and tr[i] == 2:
                j += 0.5
            elif fire and tr[i] == 1:
                j -= 0.5
        return j
    clean = [val_fn(c) for c in C]
    base_net = net_for(clean, np.ones(len(C), bool))
    rng = np.random.default_rng(seed)
    res = dict(name=name, clean_net=float(base_net))
    best, best_fit = None, -1e9
    for sg in grid:
        fits = []
        for _ in range(reps):
            v2 = [None if x is None else x + rng.normal(0, sg) for x in clean]
            fits.append(net_for(v2, np.array([h == "fit" for h in half])))
        m = float(np.mean(fits))
        if m > best_fit:
            best_fit, best = m, sg
    tests = []
    for _ in range(reps):
        v2 = [None if x is None else x + rng.normal(0, best) for x in clean]
        tests.append(net_for(v2, np.array([h == "test" for h in half])))
    res.update(sigma=best, fit=float(best_fit),
               test_mean=float(np.mean(tests)), test_p95=float(np.quantile(tests, 0.95)))
    print("%-42s clean %+.2f | noise s=%.3g fit %+.2f test %+.2f [p95 %+.2f]" % (
        name, base_net, best, best_fit, res["test_mean"], res["test_p95"]))
    return res


def margin_gate(C, var_fn, t):
    return lambda c: bool(c["chal6"] is not None and var_fn(c) is not None and var_fn(c) > t)


def polarity_map():
    import pandas as pd
    m = {}
    for f in ("r5_spectra.parquet", "r8_tims_spectra.parquet"):
        d = pd.read_parquet(W + f)
        for qk, g in d.groupby("key"):
            m.setdefault(str(qk), set()).update(str(p).lower() for p in g.pol)
    return m


def price_by_set(name, C, fire_fn, pols, n_jit=2000):
    """Per-set + weak-proxy breakdown of one gate. Weak proxy = pos-only list (the kz550-style weak
    stratum that r2w treats separately); multi-polarity (both [M+H]+ and [M-H]- rows) = non-weak proxy."""
    out = {"all": gate_prices(f"{name} | all", C, fire_fn, n_jit=n_jit)}
    for s in ("r5", "r5x", "r8"):
        out[s] = gate_prices(f"{name} | {s}", C, fire_fn,
                             pop=[c["set"] == s for c in C], n_jit=n_jit, verbose=False)
    nw = [c["set"] != "r8" and len(pols.get(c["qk"], set())) > 1 for c in C]
    out["nonweak_proxy"] = gate_prices(f"{name} | non-weak proxy (multi-pol)", C, fire_fn,
                                       pop=nw, n_jit=n_jit, verbose=False)
    return out


def main():
    B = Bench()
    FI = pickle.load(open(W + "brsig_feats_ice.pkl", "rb"))
    FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))
    C = build_context(B, FI, FG)
    pickle.dump([{k: v for k, v in c.items() if k not in ("base", "o6")} for c in C],
                open(W + "brsig_ctx.pkl", "wb"))
    ncov = sum(c["covered"] for c in C)
    print("covered lists:", ncov, "| ice-only", sum(c["has_ice"] and not c["has_gl"] for c in C),
          "| gl-only", sum(c["has_gl"] and not c["has_ice"] for c in C),
          "| both", sum(c["has_ice"] and c["has_gl"] for c in C))
    print("truth-in-25 under arm-b baseline:", sum(1 for c in C if c["trank6"] is not None))

    outs = {}
    # ---- reference: the r2b-family rules on this bench
    outs["REF_N44"] = gate_prices("REF_N44 (4/4 neural)", C, lambda c: c["votes"] == 4)
    outs["REF_N44_F"] = gate_prices("REF_N44 + fused>0 (=arm b)", C,
                                    lambda c: c["votes"] == 4 and (c["fused_margin"] or 0) > 0)
    outs["REF_N34"] = gate_prices("REF_N34 (>=3/4)", C, lambda c: (c["votes"] or 0) >= 3)

    # ---- S1: ICE/GL sim agreement
    def sim_margin(c, tag):
        z = z25(np.array([x if x is not None else np.nan for x in (c["fi"] if tag == "ice" else c["fg"])]))
        if c["chal6"] is None:
            return None
        zc, zl = z[c["chal6"]], z[c["lead6"]]
        if not (np.isfinite(zc) and np.isfinite(zl)):
            return None
        return float(zc - zl)
    outs["S1_strict"] = gate_prices("S1: N44 AND all sims agree", C, lambda c: c["votes"] == 4 and all(
        (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]))
    outs["S1_any"] = gate_prices("S1: N44 AND any sim agrees", C, lambda c: c["votes"] == 4 and any(
        (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]))
    outs["S1_only"] = gate_prices("S1b: sims all agree (no N44)", C, lambda c: all(
        (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]))
    # veto / expansion of REF_N44_F by the sims
    ref_fire = {c["qk"]: (c["votes"] == 4 and (c["fused_margin"] or 0) > 0) for c in C}
    veto = {c["qk"]: ref_fire[c["qk"]] and not all(
        (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]) for c in C}
    expand = {c["qk"]: (not ref_fire[c["qk"]]) and c["votes"] == 4 and all(
        (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]) for c in C}
    outs["S1_veto_of_ref"] = gate_prices("S1 veto: ref fires sims reject", C, lambda c: veto[c["qk"]])
    outs["S1_expand_of_ref"] = gate_prices("S1 expand: sims add beyond ref", C, lambda c: expand[c["qk"]])

    # ---- S2: fragment-explanation coverage (mean of available runner coverages)
    def cov_of(c, tag, kind="ci"):
        arr = c[kind] if tag == "ice" else (c["cg"] if kind == "ci" else c["cgc"])
        li, ch = c["lead6"], c["chal6"]
        vl = arr[li] if li is not None else None
        vc = arr[ch] if ch is not None else None
        if vl is None or vc is None or not np.isfinite(vl) or not np.isfinite(vc):
            return None
        return float(vc - vl)
    def cov_mean_margin(c, kind="cov"):
        vals = [cov_of(c, t, "ci" if kind == "cov" else "cic") for t in ("ice", "gl") if c["has_" + t]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    for kind, lab in (("cov", "intensity"), ("covc", "count")):
        for t in (0.0, 0.02, 0.05, 0.10):
            outs[f"S2_{lab}_t{t}"] = gate_prices(
                f"S2 {lab}: N44 AND cov margin>{t:g}", C,
                lambda c, t=t, k2=kind: c["votes"] == 4 and (cov_mean_margin(c, k2) or -9) > t)
        outs[f"S2_{lab}_only"] = gate_prices(
            f"S2 {lab}: cov margin>0 (no N44)", C, lambda c, k2=kind: (cov_mean_margin(c, k2) or -9) > 0)

    # ---- S3: CE-ladder consistency (r8 only; needs 20 and 60 eV sims for both candidates)
    def ladder_margin(c, kind="sim"):
        if c["set"] != "r8" or c["chal6"] is None:
            return None

        def ladders(arrs, which):
            out = []
            for d in arrs:
                s20 = d.get(20.0)
                s60 = d.get(60.0)
                if s20 is None or s60 is None:
                    return None
                out.append(s20 - s60)
            return out
        if kind == "sim":
            L = ladders(c["ice_ce"], "sim")
        else:
            L = ladders(c["ice_covce"], "cov")
        if L is None:
            return None
        return float(L[c["chal6"]] - L[c["lead6"]])
    if any(c["set"] == "r8" for c in C):
        for t in (0.0, 0.02, 0.05):
            outs[f"S3_sim_t{t}"] = gate_prices(
                f"S3 sim-ladder: N44 AND lead drops more>{t:g}", C,
                lambda c, t=t: c["votes"] == 4 and (ladder_margin(c, "sim") or -9) > t)
        outs["S3_sim_only"] = gate_prices(
            "S3 sim-ladder only (lead drops more)", C, lambda c: (ladder_margin(c, "sim") or -9) > 0)
        for t in (0.0, 0.02, 0.05):
            outs[f"S3_cov_t{t}"] = gate_prices(
                f"S3 cov-ladder: N44 AND margin>{t:g}", C,
                lambda c, t=t: c["votes"] == 4 and (ladder_margin(c, "cov") or -9) > t)
        outs["S3_cov_only"] = gate_prices(
            "S3 cov-ladder only", C, lambda c: (ladder_margin(c, "cov") or -9) > 0)

    # ---- SKILL_RULE score-noise controls for the continuous gate values
    def sim_mean_margin(c):
        vals = [sim_margin(c, t) for t in ("ice", "gl") if c["has_" + t]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    outs["NJ_S1"] = noise_jitter("noise-jitter S1 sim margin", C, sim_mean_margin,
                                 lambda c: (sim_mean_margin(c) or -9) > 0)
    outs["NJ_S2"] = noise_jitter("noise-jitter S2 coverage margin", C,
                                 lambda c: cov_mean_margin(c, "cov"), lambda c: (cov_mean_margin(c, "cov") or -9) > 0)
    if any(c["set"] == "r8" for c in C):
        outs["NJ_S3"] = noise_jitter("noise-jitter S3 ladder margin", C,
                                     lambda c: ladder_margin(c, "sim"), lambda c: (ladder_margin(c, "sim") or -9) > 0)

    json.dump(outs, open(W + "brsig_price2.json", "w"), indent=1, default=float)
    print("saved brsig_price2.json")


if __name__ == "__main__":
    main()
