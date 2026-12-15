"""IDEAS3 kill test: candidate-specific single-bond fragmentation vs the fused baseline.

Preregistration (before the test half is scored):
  Population : work/r1bench/bench_npc.json molecules with ftA GLACIER scores, >=2 scored
               candidates and a truth in the pool (the an_swap / an_iso75 population).
  Baseline   : fused = z(sc) + z(gl) + z(pop) within molecule (an_swap_main), MRR@25.
  Signal     : for each candidate structure, every heavy-heavy single-bond cleavage gives
               two connected pieces; each piece is a possible fragment ion at
               m/z = piece_mass + adduct_carrier (within +-0.02 Da and +-1 H).
               Explained peak = any piece matches it. Peak weight
               w_p = intensity_p * log((N+1)/(1+count_p)) where count_p = number of the
               molecule's candidates that explain p (IDF over the candidate set).
               frag_i = sum(w_p * explained_ip) / sum(w_p).
               This is structure-level, not composition-level: two same-formula isomers
               have different piece-mass multisets whenever their H distributions differ.
  Rule       : s = z(fused) + lam * z(frag); rank desc, ties averaged; MRR@25.
  Split      : md5(mid) parity. lam grid frozen on fit by max dMRR (tie -> smaller lam).
  Report     : test-half dMRR, 10k molecule bootstrap 95% CI, rank-1 W/L, paired
               truth-vs-rank1 diagnostic on baseline rank-1 errors.
"""
import hashlib
import json
import pickle
import sys
import time
import os

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = "C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
CACHE = f"{ROOT}/analysis/deepseek/ideas3/frag_cache.pkl"
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
TOL = 0.02
HMASS = 1.007825032
# generic ion-side neutral-loss allowances (H rearrangement and small-molecule losses);
# these are physics, not diagnostic-ion rules: applied to every candidate identically.
DELTAS = np.array([0.0, -18.010565, 18.010565, -36.02113, -27.994915, -43.989829,
                   -30.010565, -17.026549, -28.0313, -46.00548, 2.01565, -2.01565,
                   -18.010565 - 27.994915, -18.010565 - 43.989829])
SHIFT = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 1.007276,          # fragment ions usually [frag+H]+
    "[M+CH2O2-H]-": -1.007276,     # formate adduct, fragment [frag-H]-
    "[M-H2O+H]+": 1.007276 - 18.010565,
    "[M-H2O-H]-": -1.007276 - 18.010565,
    "[M-2H2O+H]+": 1.007276 - 36.02113,
}
PT = Chem.GetPeriodicTable()


def half_of(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def tie_mrr25(scores, is_truth):
    s = np.asarray(scores, float)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    t = np.where(np.asarray(is_truth) == 1)[0]
    if len(t) == 0:
        return 0.0
    r = ranks[t[0]]
    return 0.0 if r > 25 else 1.0 / r


def frag_masses(smi):
    """Sorted unique neutral masses of the two pieces of every acyclic heavy-heavy bond cut
    (each heavy atom keeps its hydrogens)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    m = np.array([PT.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(k).GetAtomicNum())
                  + mol.GetAtomWithIdx(k).GetTotalNumHs() * HMASS for k in range(n)])
    heavy = np.array([mol.GetAtomWithIdx(k).GetAtomicNum() > 1 for k in range(n)])
    adj = [[] for _ in range(n)]
    edges = []
    for bd in mol.GetBonds():
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if heavy[i] and heavy[j] and not bd.IsInRing():
            edges.append((i, j)); adj[i].append(j); adj[j].append(i)
    tot = m.sum()
    out = set()
    for (i, j) in edges:
        seen = {i}; stack = [i]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if (u == i and v == j) or (u == j and v == i):
                    continue
                if v not in seen:
                    seen.add(v); stack.append(v)
        ma = float(m[list(seen)].sum())
        out.add(round(ma, 4)); out.add(round(tot - ma, 4))
    return np.array(sorted(out))


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def pick_spectrum(m):
    best = None
    for sp in m.get("spectra") or []:
        if sp.get("adduct") in SHIFT and len(sp["mz"]) >= 5:
            if best is None or len(sp["mz"]) > len(best["mz"]):
                best = sp
    return best


def ion_masses(pred, shift):
    """Possible fragment-ion m/z: piece mass + charge carrier + neutral-loss allowance +-1 H."""
    if pred is None or len(pred) == 0:
        return np.zeros(0)
    base = pred[:, None] + shift + DELTAS[None, :]
    return np.sort(np.concatenate([base.ravel(), (base - HMASS).ravel(), (base + HMASS).ravel()]))


def explain(pred, obs_mz, obs_it, shift):
    """Return boolean array: observed peak explained by any predicted piece mass."""
    cand = ion_masses(pred, shift)
    if len(cand) == 0:
        return np.zeros(len(obs_mz), bool)
    ok = np.zeros(len(obs_mz), bool)
    for k, mz in enumerate(obs_mz):
        i = np.searchsorted(cand, mz)
        lo = max(0, i - 1); hi = min(len(cand), i + 2)
        if hi > lo and np.min(np.abs(cand[lo:hi] - mz)) <= TOL:
            ok[k] = True
    return ok


def main():
    t0 = time.time()
    bench = json.load(open(f"{D}/bench_npc.json"))
    nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
    gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))
    cache = load_cache()
    n_cached0 = len(cache)

    rows = []          # per (mid, key) signal record
    mols = []          # per molecule: list of candidate dicts + truth index
    for m in bench:
        s = nn.get(m["mid"])
        gm = gl.get(m["mid"]) or {}
        if not s or not gm:
            continue
        cs = [c for c in m["cands"] if c["key"] in s]
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        sc = np.array([s[c["key"]][2] for c in cs], float)
        pop = np.array([c["pop"] for c in cs], float)
        glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
        if not np.isfinite(glv).any():
            continue
        glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
        fused = z(sc) + z(glf) + z(pop)
        sp = pick_spectrum(m)
        rec = dict(mid=m["mid"], half=half_of(m["mid"]), smis=[c["smiles"] for c in cs],
                   keys=[c["key"] for c in cs], truth=int(next(i for i, c in enumerate(cs) if c["truth"])),
                   fused=fused, has_spec=sp is not None)
        if sp is not None:
            obs_mz = np.asarray(sp["mz"], float)
            obs_it = np.asarray(sp["it"], float)
            obs_it = obs_it / (obs_it.sum() + 1e-9)
            keep = obs_mz > 40
            obs_mz, obs_it = obs_mz[keep], obs_it[keep]
            shift = SHIFT[sp["adduct"]]
            preds = []
            for smi in rec["smis"]:
                if smi not in cache:
                    cache[smi] = frag_masses(smi)
                preds.append(cache[smi])
            ok = np.stack([explain(p, obs_mz, obs_it, shift) for p in preds], 0)  # n_cand x n_peaks
            count = ok.sum(0)
            N = len(preds)
            w = obs_it * np.log((N + 1.0) / (1.0 + count))
            denom = w.sum() + 1e-9
            frag_idf = (ok * w[None, :]).sum(1) / denom
            # plain intensity recall + predicted-mass precision (sensitivity variants)
            frag_rec = (ok * obs_it[None, :]).sum(1) / (obs_it.sum() + 1e-9)
            prec = np.zeros(N)
            for i, p in enumerate(preds):
                cand = ion_masses(p, shift)
                if len(cand) == 0:
                    continue
                j0 = np.searchsorted(obs_mz, cand - TOL)
                j1 = np.searchsorted(obs_mz, cand + TOL)
                prec[i] = (j1 > j0).mean()
            rec["frag_idf"] = frag_idf
            rec["frag_rec"] = frag_rec
            rec["frag_prec"] = prec
        mols.append(rec)
        if len(mols) % 100 == 0:
            print(f"  {len(mols)} molecules, cache {len(cache)} ({time.time()-t0:.0f}s)", flush=True)

    if len(cache) > n_cached0:
        with open(CACHE, "wb") as f:
            pickle.dump(cache, f)
    print(f"molecules {len(mols)} | with spectrum {sum(r['has_spec'] for r in mols)} | "
          f"fragment cache {len(cache)} (+{len(cache)-n_cached0}) | {time.time()-t0:.0f}s")

    # baseline + signal per molecule
    base, sig_idf, sig_rec, sig_prec, halves, mids = [], [], [], [], [], []
    for r in mols:
        ys = np.zeros(len(r["smis"])); ys[r["truth"]] = 1
        base.append(tie_mrr25(r["fused"], ys))
        halves.append(r["half"]); mids.append(r["mid"])
        if not r["has_spec"]:
            sig_idf.append(None); sig_rec.append(None); sig_prec.append(None)
        else:
            sig_idf.append(r["frag_idf"]); sig_rec.append(r["frag_rec"]); sig_prec.append(r["frag_prec"])
    base = np.array(base)
    have = np.array([s is not None for s in sig_idf])
    print(f"baseline MRR@25 {base.mean():.5f} (n={len(base)}, fit {base[np.array(halves)=='fit'].mean():.5f}, "
          f"test {base[np.array(halves)=='test'].mean():.5f}) | signal coverage {have.mean():.3f}")

    def arm_mrr(r, lam, sig):
        sig = np.asarray(sig, float)
        mask = np.isfinite(sig)
        sg = np.zeros_like(sig)
        sg[mask] = z(sig[mask])
        if not mask.any():
            return 0.0, 0.0
        s = r["fused"] + lam * sg
        ys = np.zeros(len(s)); ys[r["truth"]] = 1
        return tie_mrr25(s, ys), tie_mrr25(r["fused"], ys)

    # paired diagnostic on baseline rank-1 errors (structure-level evidence direction)
    print("\nPaired diagnostic (baseline rank-1 errors, GL-covered, signal available):")
    for name, key in (("idf", "frag_idf"), ("recall", "frag_rec"), ("precision", "frag_prec")):
        win = loss = tie = 0
        d = []
        for r in mols:
            if not r["has_spec"]:
                continue
            order = np.argsort(-r["fused"], kind="mergesort")
            r1 = order[0]
            if r1 == r["truth"]:
                continue
            v = r[key]
            if not (np.isfinite(v[r["truth"]]) and np.isfinite(v[r1])):
                continue
            diff = v[r["truth"]] - v[r1]
            d.append(diff)
            if diff > 1e-12: win += 1
            elif diff < -1e-12: loss += 1
            else: tie += 1
        d = np.array(d)
        print(f"  {name:9s}: truth>impostor {win}  < {loss}  = {tie}  mean diff {d.mean():+.4f}")

    # fit-frozen lambda
    print("\nLambda grid (primary = frag_idf):")
    fit_idx = [i for i, h in enumerate(halves) if h == "fit"]
    test_idx = [i for i, h in enumerate(halves) if h == "test"]
    grid = []
    for lam in GRID:
        d_fit = np.mean([arm_mrr(mols[i], lam, sig_idf[i])[0] - base[i] for i in fit_idx if sig_idf[i] is not None])
        d_tst = np.mean([arm_mrr(mols[i], lam, sig_idf[i])[0] - base[i] for i in test_idx if sig_idf[i] is not None])
        grid.append((lam, d_fit, d_tst))
        print(f"  lam {lam:4.2f}: fit dMRR {d_fit:+.5f}   test dMRR {d_tst:+.5f}")
    lam = max(grid, key=lambda t: (t[1], -t[0]))[0]
    print(f"FROZEN lam {lam}")

    # test-half CI + rank-1 W/L
    d = np.array([arm_mrr(mols[i], lam, sig_idf[i])[0] - base[i] for i in test_idx if sig_idf[i] is not None])
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    W = L = 0
    for i in test_idx:
        if sig_idf[i] is None:
            continue
        a, b = arm_mrr(mols[i], lam, sig_idf[i])
        if a > b + 1e-12:
            W += 1
        elif a < b - 1e-12:
            L += 1
    print(f"TEST lam {lam}: dMRR {d.mean():+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]  "
          f"improved/dropped {W}/{L}  n={len(d)}")
    dall = np.array([arm_mrr(mols[i], lam, sig_idf[i])[0] - base[i] for i in range(len(mols)) if sig_idf[i] is not None])
    print(f"ALL  lam {lam}: dMRR {dall.mean():+.5f}  W/L {int((dall>1e-12).sum())}/{int((dall<-1e-12).sum())}")

    # sensitivity: other signal forms at the same frozen lam and at their own best fit lam
    for name, sig in (("recall", sig_rec), ("precision", sig_prec)):
        g = []
        for lam2 in GRID:
            dfit = np.mean([arm_mrr(mols[i], lam2, sig[i])[0] - base[i] for i in fit_idx if sig[i] is not None])
            g.append((dfit, lam2))
        l2 = max(g)[1]
        dt = np.mean([arm_mrr(mols[i], l2, sig[i])[0] - base[i] for i in test_idx if sig[i] is not None])
        print(f"sensitivity {name:9s}: own fit lam {l2:4.2f} test dMRR {dt:+.5f}")

    # rank-1 W/L for the primary arm on ALL
    json.dump(dict(n=len(mols), coverage=float(have.mean()), baseline=float(base.mean()),
                   frozen_lam=lam, grid=[dict(lam=t[0], fit=float(t[1]), test=float(t[2])) for t in grid],
                   test=dict(dMRR=float(d.mean()), lo=float(lo), hi=float(hi), W=int(W), L=int(L), n=len(d)),
                   all=dict(dMRR=float(dall.mean()))),
              open(f"{ROOT}/analysis/deepseek/ideas3/frag_result.json", "w"), indent=1)
    print("saved frag_result.json")


if __name__ == "__main__":
    main()
