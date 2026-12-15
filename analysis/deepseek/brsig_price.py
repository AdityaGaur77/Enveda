"""BR_SIG pricing: rank 1<->2 swap gates on the r5 (150 clean + 39 extra) and r8 (timsTOF 104)
non-example lists. Template = research/r1211/r3_rule.py (the r2b/r2d/r2w pricing the main log cites):
  - baseline ranking: e160 4-scorer z-fusion (v10 .48 / v9 .22 / cp .16 / v11 .14) over the scored prefix;
  - a gate selects lists where rank 2 moves to rank 1: rescue +0.5 units (truth at rank 2), break -0.5 (truth at rank 1);
  - random-jitter control: same fire count, random eligible lists, same challenger mix, 2000 draws (mean, p95);
  - 50/50 md5 halves; net in units (sum of reciprocal-rank deltas over the set).
Gates:
  N44   4/4 neural z-prefer rank 2 (the r2b-family reference, no fused>0, no coverage requirement)
  S1    N44 AND every available ICE/GL sim z-prefers rank 2 (sim agreement gate)
  S1b   sim-only: every available ICE/GL sim z-prefers rank 2 (no neural requirement)
  S2    N44 AND fragment-explanation coverage of rank 2 > rank 1 (margin t fit on half A)
  S2b   coverage-only swap with margin t
  S3    (r8) N44 AND CE-ladder: lead's sim drops more across the 20->60 eV ladder than rank 2's
  S4    adduct-set consistency: rank 2's neutral mass explains every observed adduct row within tol ppm,
        rank 1 misses at least one row
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
R = r"C:/Users/adity/Downloads/Enveda/"
MODELS = ["v10", "v9", "cp", "v11"]
WLAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)

# adduct -> (multiplier, charge-carrier delta)  implied neutral = (prec - delta) / mult
ADUCT = {
    "[M+H]+": (1.0, 1.00727646),
    "[M-H]-": (1.0, -1.00727646),
    "[M+Na]+": (1.0, 22.989218),
    "[M-H+Na]+": (1.0, 22.989218 - 1.00782503),  # not expected, kept for safety
    "[2M+H]+": (2.0, 1.00727646),
    "[2M+Na]+": (2.0, 22.989218),
    "[2M-H]-": (2.0, -1.00727646),
    "[M+NH4]+": (1.0, 18.033823),
    "[M+CH2O2-H]-": (1.0, -44.998201),           # M + CH2O2 - H+  ->  M = prec - 46.005477 + 1.00727646
    "[M+CH3COO-H]-": (1.0, -58.913893),
    "[M+K]+": (1.0, 38.963158),
}


def implied_neutral(adduct, prec):
    k = ADUCT.get(adduct)
    if k is None:
        return None
    m, d = k
    return (prec - d) / m


def zlist(v):
    a = np.asarray(v, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.where(ok, 0.0, np.nan)
    mu, sd = a[ok].mean(), a[ok].std()
    if sd < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return np.where(ok, (a - mu) / sd, np.nan)


class Bench:
    """Loads the bench rows + full score arrays; computes the baseline fused ranking once."""

    def __init__(self):
        B = pd.read_pickle(W + "brsig_bench.pkl")
        S = {}
        for pkl in ("r5_scores_300.pkl", "r5_scores_300_extra.pkl", "r8_tims_scores_300.pkl"):
            for r in pd.read_pickle(W + pkl)["rows"]:
                S[str(r["qk"])] = r
        self.rows = []
        for b in B.itertuples(index=False):
            r = S[str(b.qk)]
            keys = [str(k) for k in r["keys"]]
            smis = [str(s) for s in r["smiles"]]
            n = int(b.n)
            Z = {m: zlist(np.asarray(r[m][:n], float)) for m in MODELS}
            Zsan = zlist(np.asarray(r["san"][:n], float))
            fused = np.zeros(n)
            ok_any = np.zeros(n, bool)
            for m in MODELS:
                z = Z[m]
                ok = np.isfinite(z)
                ok_any |= ok
                fused += WLAM[m] * np.where(ok, z, 0.0)
            fused = np.where(ok_any, fused, np.nan)
            order = np.argsort(-np.nan_to_num(fused, nan=-1e9), kind="stable")
            chal_i = int(b.chal_i) if b.chal_i is not None and b.chal_i == b.chal_i else (int(order[1]) if n > 1 else None)
            assert int(order[0]) == int(b.lead_i) and (chal_i is None or int(order[1]) == chal_i), (b.qk,)
            self.rows.append(dict(
                qk=str(b.qk), set=str(b.set), half=str(b.half), n=n, keys=keys, smis=smis,
                truth=str(b.truth), truth_in=bool(b.truth_in), trank=(None if b.trank is None or b.trank != b.trank else int(b.trank)),
                order=order, Z=Z, Zsan=Zsan, fused=fused,
                lead_i=int(b.lead_i), chal_i=chal_i, specs=list(b.specs),
            ))
        print("bench rows", len(self.rows), "truth-in", sum(x["truth_in"] for x in self.rows))


def chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    fc, fm = {}, {}

    def formula(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s) if s else None
            fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        return fc[s]

    def exactmass(s):
        if s not in fm:
            m = Chem.MolFromSmiles(s) if s else None
            fm[s] = float(rdMolDescriptors.CalcExactMolWt(m)) if m is not None else None
        return fm[s]
    return formula, exactmass


def move_units(tr, fired, chal_i):
    """Swap rank 2 (index chal_i=1) to rank 1 on fired lists; return the per-list RR deltas and W/L."""
    dv = np.zeros(len(tr))
    resc = brk = 0
    for i, fire in enumerate(fired):
        if not fire or tr[i] is None:
            continue
        k = chal_i[i] + 1
        if tr[i] == k:
            dv[i] = 1.0 - 1.0 / k
            resc += 1
        elif tr[i] == 1:
            dv[i] = 1.0 / k - 1.0
            brk += 1
    return dv, resc, brk


def price(name, B, gate_fn, pop=None, n_jit=2000, seed=0, verbose=True):
    """gate_fn(row) -> bool fire. pop = boolean mask over B.rows restricting the eligible population."""
    tr = [r["trank"] for r in B.rows]
    elig = np.array([r["n"] > 1 and r["truth_in"] for r in B.rows]) if pop is None else np.asarray(pop, bool)
    fired = np.array([bool(gate_fn(r)) for r in B.rows]) & elig
    chal_i = [r["chal_i"] for r in B.rows]
    dv, resc, brk = move_units(tr, fired, chal_i)
    idx = np.where(elig)[0]
    rng = np.random.default_rng(seed)
    k = int(fired.sum())
    jit = []
    if k and len(idx):
        for _ in range(n_jit):
            f2 = np.zeros(len(tr), bool)
            f2[rng.choice(idx, k, replace=False)] = True
            j, _, _ = move_units(tr, f2, chal_i)
            jit.append(j.sum())
    halves = {}
    for h in ("fit", "test"):
        m = elig & np.array([r["half"] == h for r in B.rows])
        j, rc, bk = move_units(tr, fired & m, chal_i)
        halves[h] = dict(fires=int((fired & m).sum()), resc=rc, brk=bk, net=float(j.sum()))
    boot = []
    if k:
        sub = dv[idx]
        for _ in range(2000):
            boot.append(sub[rng.choice(len(idx), len(idx))].sum())
    out = dict(name=name, pop=int(elig.sum()), fires=k, resc=resc, brk=brk, net=float(dv.sum()),
               jit_mean=float(np.mean(jit)) if jit else 0.0, jit_p95=float(np.quantile(jit, 0.95)) if jit else 0.0,
               halves=halves, boot=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else [0, 0])
    if verbose:
        print("%-38s pop %4d fires %3d resc %3d brk %3d net %+.2f  jit %+.2f/p95 %+.2f  fit %+.2f test %+.2f" % (
            name, out["pop"], k, resc, brk, out["net"], out["jit_mean"], out["jit_p95"],
            halves["fit"]["net"], halves["test"]["net"]))
    return out


def n44_votes(r):
    """4/4 neural z-prefer rank 2 over rank 1; also return per-model vote count."""
    li, ci = r["lead_i"], r["chal_i"]
    if ci is None:
        return None
    v = 0
    for m in MODELS:
        zl, zc = r["Z"][m][li], r["Z"][m][ci]
        if not (np.isfinite(zl) and np.isfinite(zc)):
            return None
        v += int(zc > zl)
    return v


# --------------------------------------------------------------------------- S4: adduct-set consistency ----
def adduct_signal(r, ch, tol_ppm):
    """(lead_ok, chal_ok, n_rows, n_checked): candidate neutral mass explains every observed adduct row."""
    li, ci = r["lead_i"], r["chal_i"]
    if ci is None or not r["specs"]:
        return None
    ml = ch.exactmass(r["smis"][li])
    mc = ch.exactmass(r["smis"][ci])
    if ml is None or mc is None:
        return None
    okl = okc = 0
    n = 0
    for ad, prec, ce, mxmz in r["specs"]:
        m = implied_neutral(ad, prec)
        if m is None or m <= 0:
            continue
        n += 1
        okl += abs(ml - m) / m * 1e6 <= tol_ppm
        okc += abs(mc - m) / m * 1e6 <= tol_ppm
    if n == 0:
        return None
    return (okl == n, okc == n, n, okl, okc)


def run_s4(B, ch, grid=(2.0, 5.0, 10.0, 20.0, 50.0)):
    outs = {}
    # reach: queries with >=2 usable adduct rows
    multi = [r for r in B.rows if sum(1 for ad, *_ in r["specs"] if ad in ADUCT) >= 2]
    print("S4 reach: multi-adduct rows lists %d (r5 %d r5x %d r8 %d)" % (
        len(multi), sum(1 for r in multi if r["set"] == "r5"), sum(1 for r in multi if r["set"] == "r5x"),
        sum(1 for r in multi if r["set"] == "r8")))
    for tol in grid:
        sig = {r["qk"]: adduct_signal(r, ch, tol) for r in B.rows}

        def g_all(r):
            s = sig[r["qk"]]
            return bool(s and (not s[0]) and s[1])
        outs[f"S4 adduct-explains-all tol{tol:g}"] = price(f"S4 adduct-all tol{tol:g}", B, g_all)

        def g_imp(r):
            s = sig[r["qk"]]
            return bool(s and s[1] and not s[0] and s[3] < s[2])
        outs[f"S4 lead-miss chal-all tol{tol:g}"] = price(f"S4 lead-miss chal-all tol{tol:g}", B, g_imp)
    return outs


def main():
    B = Bench()
    formula, exactmass = chem()
    ch = type("Ch", (), {})()
    ch.formula, ch.exactmass = formula, exactmass
    outs = {}
    # reference gate: 4/4 neural (against the fused4 argmax this cannot fire: the leader IS the fused
    # argmax of the same scores -> structural 0 reach offline; the r2b context is priced on the
    # 6-scorer baseline once ICE/GL sims land, see brsig_price2.py)
    outs["N44"] = price("N44 (4/4 neural, rank2)", B, lambda r: n44_votes(r) == 4)
    outs["N34"] = price("N34 (>=3/4 neural, rank2)", B, lambda r: (n44_votes(r) or 0) >= 3)
    outs.update(run_s4(B, ch))
    json.dump(outs, open(W + "brsig_price_s4.json", "w"), indent=1, default=float)
    print("saved brsig_price_s4.json")


if __name__ == "__main__":
    sys.exit(main())
