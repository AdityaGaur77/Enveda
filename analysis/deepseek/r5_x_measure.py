"""R5 lens X (disagreement) — measurement on clean bench_npc.

Pre-registered before any test-half number was read:
- 6 proxy scorers on the same candidates: 4 neural checkpoints (best_validation,
  control, synth, specbridge_msnlib) + GLACIER ftA + GLACIER stock. The real p531 six
  are ICE, GL, V10, V9, V7CP, V11; ICE has no bench dump, so the two GL tags + 4
  independent neural checkpoints stand in for *scorer disagreement*, the quantity tested.
- Baseline = shipped bench blend z(sc)+z(gl)+z(pop), best_validation + ftA, as
  an_swap_main.py. md5(mid) parity fit/test.
- Diagnostic A: per molecule, count scorers whose top-1 over the 25 fused candidates
  differs from the baseline leader; cross-tab with truth-at-leader.
- Diagnostic B: 'solo dissenter' = neural proxy with lowest mean Spearman rho to the
  other five on the FIT half (structural analog of V11, the only joint/isomer scorer).
  Cases where the other five prefer a same-formula challenger and one scorer prefers
  the leader: truth-at-leader vs truth-at-challenger.
- Arm: DISAGREEMENT-ROBUST score. adjusted = fused + lam*z(A), A in
  {min_s z_s, low2_s z_s, support_s = mean(1[z_s>0])} over the 6 proxies; lambda grid
  frozen on fit by max fit dMRR. This is an aggregation change, not a fusion weight
  change and not a rank-1 swap/gate with a cap.
- Control: random jitter, same lambda grid, 300 draws, fit-selected per draw,
  added with the same z-scale; the convexity null from ideas3_dsv4f.
- Metrics: tie-averaged MRR@25 (exact idea3/random_control convention), 10k bootstrap
  CI on TEST half, rank-1 W/L, paired per molecule.
"""
import hashlib
import json
import sys

import numpy as np
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
SCORERS = ["best", "control", "synth", "msn", "ftA", "stk"]


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def mrr25(s, y):
    s = np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    t = np.where(np.asarray(y) == 1)[0]
    r = ranks[t[0]]
    return 0.0 if r > 25 else 1.0 / r


def boot_ci(d, rng, nboot=10000):
    d = np.asarray(d, float)
    n = len(d)
    idx = rng.integers(0, n, size=(nboot, n))
    b = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def load():
    bench = json.load(open(f"{D}/bench_npc.json", encoding="utf-8"))
    paths = {
        "best": "scores_neural_best_validation_model_npc.json",
        "control": "scores_neural_control_npc.json",
        "synth": "scores_neural_synth_npc.json",
        "msn": "scores_neural_specbridge_msnlib_npc.json",
        "kek": "scores_neural_specbridge_msgym_kekule_npc.json",
        "aro": "scores_neural_specbridge_msgym_aromatic_npc.json",
        "sve": "scores_neural_specbridge_sverse_npc.json",
        "ftA": "scores_glacier_ftA_bench_npc.json",
        "stk": "scores_glacier_stock_bench_npc.json",
    }
    return bench, {k: json.load(open(f"{D}/{v}", encoding="utf-8")) for k, v in paths.items()}


def build(bench, dat):
    rows = []
    for m in bench:
        mid = m["mid"]
        s = dat["best"].get(mid)
        if not s:
            continue
        cs = [c for c in m["cands"] if c["key"] in s]
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        keys = [c["key"] for c in cs]
        smis = [c["smiles"] for c in cs]
        forms = [c.get("formula", "") for c in cs]
        Z = {}
        for k in ["best", "control", "synth", "msn", "kek", "aro", "sve"]:
            d = dat[k].get(mid) or {}
            if all(x in d for x in keys):
                Z[k] = z([float(d[x][2]) for x in keys])
        for k in ["ftA", "stk"]:
            d = dat[k].get(mid) or {}
            v = np.array([float(d.get(sm, np.nan)) for sm in smis], float)
            if np.isfinite(v).any():
                Z[k] = z(np.nan_to_num(v, nan=np.nanmin(v[np.isfinite(v)])))
        if not all(k in Z for k in SCORERS):
            continue
        sc = np.array([float(s[x][2]) for x in keys], float)
        pop = np.array([c["pop"] for c in cs], float)
        fused = z(sc) + Z["ftA"] + z(pop)  # z(gl) matches an_swap (gl already z-scored here)
        y = np.array([int(c["truth"]) for c in cs])
        ti = int(np.where(y == 1)[0][0])
        order = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
        top = order[:25]
        lead = top[0]
        same = [i for i in top[1:] if forms[i] == forms[lead]]
        rows.append(dict(mid=mid, h=half_of(mid), n=len(cs), smis=smis, forms=forms,
                         Z={k: Z[k] for k in SCORERS}, fused=fused, y=y, ti=ti,
                         lead=lead, top=top, same=same))
    return rows


def main():
    bench, dat = load()
    rows = build(bench, dat)
    fit = [r for r in rows if r["h"] == "fit"]
    test = [r for r in rows if r["h"] == "test"]
    print(f"molecules with 6 proxies: {len(rows)} (fit {len(fit)} / test {len(test)})")
    base = np.array([mrr25(r["fused"], r["y"]) for r in rows])
    bf = np.array([mrr25(r["fused"], r["y"]) for r in fit])
    bt = np.array([mrr25(r["fused"], r["y"]) for r in test])
    print(f"baseline tie-avg MRR@25: {base.mean():.5f} (fit {bf.mean():.5f} / test {bt.mean():.5f})")
    print(f"baseline rank-1 accuracy: {np.mean([r['lead']==r['ti'] for r in rows]):.3f} "
          f"(fit {np.mean([r['lead']==r['ti'] for r in fit]):.3f} / test {np.mean([r['lead']==r['ti'] for r in test]):.3f})")

    # ---- Diagnostic A: scorer top-1 disagreement with the baseline leader
    def top1(r, k):
        zz = r["Z"][k]
        return int(np.argmax(zz))  # ties broken by lowest index (deterministic)
    dis = np.array([sum(top1(r, k) != r["lead"] for k in SCORERS) for r in rows])
    lead_ok = np.array([r["lead"] == r["ti"] for r in rows])
    print("\nDiagnostic A — # of 6 scorers whose top-1 != baseline leader, vs P(leader is truth):")
    for d in range(7):
        m = dis == d
        if m.sum():
            print(f"  d={d}: n={m.sum():4d}  P(truth@1)={lead_ok[m].mean():.3f}  "
                  f"mean baseline MRR={base[m].mean():.4f}")
    allm = dis == len(SCORERS)
    print(f"  ALL-SIX-DISAGREE: n={allm.sum()}, truth@leader {lead_ok[allm].sum()}/{allm.sum()}")

    # ---- Diagnostic B: designate the solo-dissent proxy on the FIT half
    cors = {}
    for k in ["best", "control", "synth", "msn"]:
        vals = []
        for kk in ["best", "control", "synth", "msn", "ftA", "stk"]:
            if kk == k:
                continue
            rs = [spearmanr(r["Z"][k], r["Z"][kk]).statistic for r in fit]
            vals.append(np.nanmean(rs))
        cors[k] = float(np.mean(vals))
    dissenter = min(cors, key=cors.get)
    print(f"\nDiagnostic B — mean Spearman to other 5 on fit: {cors}")
    print(f"  designated solo-dissent proxy (lowest rho, V11 analog): {dissenter}")
    # cases: exactly one scorer disagrees and it is the designated one
    one = np.array([int(d == 1 and top1(r, dissenter) != r["lead"]) for d, r in zip(dis, rows)])
    # cases where OTHER scorers prefer a same-formula challenger above the leader
    ch = []
    for r, dn in zip(rows, one):
        if not dn:
            continue
        cands = [i for i in r["same"] if r["Z"][dissenter][i] < r["Z"][dissenter][r["lead"]]]
        if not cands:
            continue
        c = max(cands, key=lambda i: np.mean([r["Z"][k][i] - r["Z"][k][r["lead"]]
                                              for k in SCORERS if k != dissenter]))
        ch.append((r, c))
    wt = sum(r["ti"] == r["lead"] for r, c in ch)
    wc = sum(r["ti"] == c for r, c in ch)
    print(f"  solo-{dissenter}-dissent + other-5 prefer a same-formula challenger: n={len(ch)}, "
          f"truth@leader {wt}, truth@challenger {wc}")

    # ---- Arm: disagreement-robust aggregate
    def feat(r, kind):
        M = np.stack([r["Z"][k] for k in SCORERS])  # (6,n)
        if kind == "min":
            return M.min(axis=0)
        if kind == "low2":
            return np.sort(M, axis=0)[1:3].mean(axis=0)
        if kind == "support":
            return (M > 0).mean(axis=0)
        raise ValueError(kind)
    rng = np.random.default_rng(0)
    for kind in ["min", "low2", "support"]:
        F = {r["mid"]: z(feat(r, kind)) for r in rows}
        def dvec(sub, lam, noise=None):
            out = []
            for r in sub:
                if noise is None:
                    adj = r["fused"] + lam * F[r["mid"]]
                else:
                    adj = r["fused"] + lam * z(noise[r["mid"]])
                out.append(mrr25(adj, r["y"]) - mrr25(r["fused"], r["y"]))
            return np.array(out)
        fitg = np.array([dvec(fit, l).mean() for l in GRID])
        k = int(np.argmax(fitg))
        lam = GRID[k]
        dtest = dvec(test, lam)
        m, lo, hi = boot_ci(dtest, rng)
        # rank-1 W/L: truth promoted to 1 or demoted from 1
        W = L = 0
        for r in test:
            adj = r["fused"] + lam * F[r["mid"]]
            o0 = sorted(range(r["n"]), key=lambda i: (-r["fused"][i], r["smis"][i]))
            o1 = sorted(range(r["n"]), key=lambda i: (-adj[i], r["smis"][i]))
            r0, r1 = o0[0], o1[0]
            if r0 == r["ti"] and r1 != r["ti"]:
                L += 1
            elif r0 != r["ti"] and r1 == r["ti"]:
                W += 1
        print(f"\nARM {kind}: fit grid {np.round(fitg,5).tolist()} -> lambda* {lam}")
        print(f"  TEST dMRR {m:+.5f} CI95 [{lo:+.5f},{hi:+.5f}]  rank-1 W/L {W}/{L}")
        # control
        testc, fitc, frac = [], [], []
        for rep in range(300):
            noise = {r["mid"]: rng.normal(size=r["n"]) for r in rows}
            fg = np.array([dvec(fit, l, noise).mean() for l in GRID])
            kk = int(np.argmax(fg))
            testc.append(dvec(test, GRID[kk], noise).mean())
            fitc.append(fg[kk])
            frac.append(testc[-1] >= m)
        tc = np.array(testc)
        print(f"  CONTROL (300 draws, fit-selected): mean {tc.mean():+.5f} p50 {np.percentile(tc,50):+.5f} "
              f"p95 {np.percentile(tc,95):+.5f}  share >= arm {np.mean(frac):.3f}")


if __name__ == "__main__":
    main()
