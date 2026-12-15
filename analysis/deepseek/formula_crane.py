"""Formula crane: enumerate CHNOPS(+Cl) formulas consistent with the recorded
precursor m/z at a tight mass tolerance, and measure how often the true formula
is rank 1 / top-5 / top-10 under a cheap heuristic.

Read-only on data/.  CPU only, no network, no model.

Why this exists
---------------
Every de novo generator worth using (MS2Forge, FRIGID, MS-BART, DiffMS) is
*formula-conditioned*: it needs the molecular formula first.  So the achievable
ceiling of a generative tier is capped by this file's numbers, not by the
generator.  It is also a model-free measurement, so unlike every offline
panel in this project it cannot be tuned to look good.

Method
------
1. Invert the recorded adduct exactly, including the electron mass:
       m/z = (n*M + delta_mass - z*m_e) / |z|
       => M = (|z|*m/z + z*m_e - delta_mass) / n
   (n = 1 for [M+..], 2 for [2M+..]; z signed charge; delta_mass is the mass of
   the atoms added, e.g. +H for [M+H]+, +CH2O2-H for [M+CH2O2-H]-.)
   Dropping the electron term costs 1.8 ppm at m/z 300 -- a third of the whole
   tolerance window -- so it is not optional.
2. Enumerate C,N,O,P,S,Cl on a fixed grid; derive H from the residual mass
   (H = round((M - m_heavy)/m_H)) and keep the formula only if the *whole*
   formula sits within tol ppm of M.  This makes the tolerance apply to the
   formula, not to a subset of the atoms.
3. Hard filters: RDBE in [0,15] (integer), H >= 1, C >= 1, N<=6, O<=24,
   P<=3, S<=3, Cl<=3.
4. Score two rankers:
     ppm_only : |ppm|
     hybrid   : |ppm|/3 + element-ratio plausibility (natural-product priors)
   and report rank-1 / top-5 / top-10 for both, overall and by neutral mass.

Honest bookkeeping
------------------
Rows whose true structure contains an element outside {C,H,N,O,P,S,Cl} (F, Br,
I, Si, B, Se, ...) are reported separately as out-of-scope: no CHNOPS+Cl
enumeration can contain them, so including them would understate nothing and
overstate nothing -- they are simply not this tool's population.

Usage:  py -3.14 -X utf8 analysis/deepseek/formula_crane.py
Writes: analysis/deepseek/formula_crane.json
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
RDLogger.DisableLog("rdApp.*")

TRAIN = r"C:\Users\adity\Downloads\Enveda\data\train.parquet"
OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\formula_crane.json"

N_ROWS = 5000
TOL_PPM = 3.0
TOL_PPM_ALT = (1.0, 3.0, 5.0, 10.0)   # reported alongside, same candidate grid
RDBE_MAX = 15.0
SEED = 20261129

# ---------------------------------------------------------------------------
# atomic data (monoisotopic, Da)
# ---------------------------------------------------------------------------
M = {
    "C": 12.0,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "P": 30.97376199842,
    "S": 31.97207117440,
    "Cl": 34.96885268200,
    "Na": 22.98976928200,
    "K": 38.96370648640,
    "Br": 78.91833760000,
}
M_E = 0.00054857990907
ELEMS = ("C", "H", "N", "O", "P", "S", "Cl")

# element limits for the enumeration
LIM = {"C": (1, 70), "N": (0, 6), "O": (0, 24), "P": (0, 3), "S": (0, 3), "Cl": (0, 3)}


def parse_adduct(s: str):
    """'[2M+CH2O2-H]-' -> (n=2, delta={'C':1,'H':1,'O':2}, z=-1).  None if unknown."""
    if not isinstance(s, str):
        return None
    m = re.match(r"^\[(.+?)\](\d*)([+-])$", s.strip())
    if not m:
        return None
    body, chg, sign = m.groups()
    z = int(chg) if chg else 1
    if sign == "-":
        z = -z
    mm = re.match(r"^(\d*)M(.*)$", body)
    if not mm:
        return None
    n = int(mm.group(1)) if mm.group(1) else 1
    rest = mm.group(2)
    delta: dict[str, int] = {}
    i = 0
    while i < len(rest):
        if rest[i] not in "+-":
            return None
        sgn = 1 if rest[i] == "+" else -1
        i += 1
        j = i
        while j < len(rest) and rest[j].isdigit():
            j += 1
        coef = int(rest[i:j]) if j > i else 1
        i = j
        toks = []
        while i < len(rest) and rest[i] not in "+-":
            mk = re.match(r"([A-Z][a-z]?)(\d*)", rest[i:])
            if not mk:
                return None
            toks.append((mk.group(1), int(mk.group(2) or 1)))
            i += mk.end()
        if not toks:
            return None
        for el, cnt in toks:
            if el not in M:
                return None
            delta[el] = delta.get(el, 0) + sgn * coef * cnt
    return n, delta, z


def neutral_mass(mz: float, parsed) -> float | None:
    n, delta, z = parsed
    dmass = sum(M[el] * c for el, c in delta.items())
    m = (abs(z) * mz + z * M_E - dmass) / n
    return m if np.isfinite(m) else None


def theory_mz(truth_counts, parsed) -> float | None:
    """Forward model: m/z implied by the true formula and the recorded adduct."""
    n, delta, z = parsed
    dmass = sum(M[el] * c for el, c in delta.items())
    mtrue = sum(M[el] * c for el, c in truth_counts.items() if el in M)
    return (n * mtrue + dmass - z * M_E) / abs(z)


# ---------------------------------------------------------------------------
# truth formula
# ---------------------------------------------------------------------------
def formula_counts(smiles: str):
    """Hill formula from SMILES -> dict of counts, or None."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    try:
        f = CalcMolFormula(mol)
    except Exception:
        return None
    f = re.sub(r"[+-]\d*$", "", f).replace("+", "").replace("-", "")
    f = re.sub(r"^\d*", "", f)
    cnt: dict[str, int] = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el:
            cnt[el] = cnt.get(el, 0) + (int(num) if num else 1)
    return cnt


# ---------------------------------------------------------------------------
# candidate grid (built once)
# ---------------------------------------------------------------------------
def build_grid(seed=0):
    cs = np.arange(LIM["C"][0], LIM["C"][1] + 1, dtype=np.int16)
    ns = np.arange(LIM["N"][0], LIM["N"][1] + 1, dtype=np.int16)
    os_ = np.arange(LIM["O"][0], LIM["O"][1] + 1, dtype=np.int16)
    ps = np.arange(LIM["P"][0], LIM["P"][1] + 1, dtype=np.int16)
    ss = np.arange(LIM["S"][0], LIM["S"][1] + 1, dtype=np.int16)
    cls = np.arange(LIM["Cl"][0], LIM["Cl"][1] + 1, dtype=np.int16)
    C, N, O, P, S, Cl = np.meshgrid(cs, ns, os_, ps, ss, cls, indexing="ij")
    C, N, O, P, S, Cl = (a.ravel() for a in (C, N, O, P, S, Cl))
    mass = (C * M["C"] + N * M["N"] + O * M["O"]
            + P * M["P"] + S * M["S"] + Cl * M["Cl"])
    order = np.argsort(mass, kind="stable")
    return dict(C=C[order], N=N[order], O=O[order], P=P[order], S=S[order],
                Cl=Cl[order], mass=mass[order])


def enumerate_one(G, target: float, tol_ppm: float):
    """Return (formulas, ppms) for one neutral mass target."""
    tol = tol_ppm * 1e-6 * target
    hi = np.searchsorted(G["mass"], target + tol, side="right")
    if hi == 0:
        return None
    mh = G["mass"][:hi]
    res = target - mh
    h = np.rint(res / M["H"]).astype(np.int16)
    err = np.abs(res - h * M["H"])
    ok = (err <= tol) & (h >= 1)
    if not ok.any():
        return None
    C = G["C"][:hi][ok].astype(np.int32)
    N = G["N"][:hi][ok].astype(np.int32)
    O = G["O"][:hi][ok].astype(np.int32)
    P = G["P"][:hi][ok].astype(np.int32)
    S = G["S"][:hi][ok].astype(np.int32)
    Cl = G["Cl"][:hi][ok].astype(np.int32)
    H = h[ok].astype(np.int32)
    dbe = 1 + C - (H + Cl) / 2.0 + (N + P) / 2.0
    ok2 = (dbe >= -1e-9) & (dbe <= RDBE_MAX) & (np.abs(dbe - np.rint(dbe)) < 1e-6)
    if not ok2.any():
        return None
    C, N, O, P, S, Cl, H, dbe = (a[ok2] for a in (C, N, O, P, S, Cl, H, dbe))
    mass = (C * M["C"] + H * M["H"] + N * M["N"] + O * M["O"]
            + P * M["P"] + S * M["S"] + Cl * M["Cl"])
    ppm = (mass - target) / target * 1e6
    return dict(C=C, H=H, N=N, O=O, P=P, S=S, Cl=Cl, dbe=dbe, ppm=ppm)


def key_of(row_counts):
    """canonical hashable key, order C,H,N,O,P,S,Cl"""
    return tuple(int(row_counts.get(e, 0)) for e in ELEMS)


def score_ppm(cand):
    return np.abs(cand["ppm"])


def score_hybrid(cand):
    """ppm (normalised to the 3 ppm window) + natural-product element priors.

    Deliberately crude and un-fitted: the point is to know whether *any* cheap
    chemical plausibility beats pure mass error, not to squeeze this number.
    """
    C = cand["C"].astype(np.float64)
    H = cand["H"].astype(np.float64)
    N = cand["N"].astype(np.float64)
    O = cand["O"].astype(np.float64)
    P = cand["P"].astype(np.float64)
    S = cand["S"].astype(np.float64)
    Cl = cand["Cl"].astype(np.float64)
    dbe = cand["dbe"]
    hc = H / C
    oc = O / C
    nc = N / C
    s = np.abs(cand["ppm"]) / 3.0
    s = s + 1.5 * np.maximum(0.0, 0.5 - hc) + 1.5 * np.maximum(0.0, hc - 2.5)
    s = s + 1.0 * np.maximum(0.0, oc - 1.2) + 1.0 * np.maximum(0.0, nc - 0.5)
    s = s + 0.5 * P + 0.6 * np.maximum(0.0, S - 1) + 0.8 * np.maximum(0.0, Cl - 1)
    s = s + 0.15 * np.maximum(0.0, dbe - 12.0)
    s = s + 0.05 * np.maximum(0.0, (C + N + O + P + S + Cl) - 20.0)
    return s


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def sample_rows(n_target: int, seed: int):
    """Uniform random sample without replacement, streaming over row groups.

    Random-priority method: keep the n_target smallest U(0,1) draws seen so far.
    Exact uniform sample, and only the sampled rows are materialised.
    """
    pf = pq.ParquetFile(TRAIN)
    cols = ["normalized_smiles", "adduct", "precursor_mz", "molecular_formula"]
    rng = np.random.default_rng(seed)
    prio = np.empty(0)
    keep = []  # list of (prio, smiles, adduct, mz, formula_col)
    seen = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        b = t.num_rows
        seen += b
        p = rng.random(b)
        smiles = t["normalized_smiles"].to_pylist()
        adduct = t["adduct"].to_pylist()
        mz = t["precursor_mz"].to_pylist()
        fcol = t["molecular_formula"].to_pylist()
        cand_p = np.concatenate([prio, p])
        cand_i = np.concatenate([np.arange(len(keep), dtype=np.int64), -1 - np.arange(b, dtype=np.int64)])
        sel = np.argsort(cand_p, kind="stable")[:n_target]
        new_keep = []
        new_prio = cand_p[sel]
        for s_, i_ in zip(new_prio, cand_i[sel]):
            if i_ >= 0:
                new_keep.append(keep[i_])
            else:
                j = int(-1 - i_)
                new_keep.append((float(p[j]), smiles[j], adduct[j], mz[j], fcol[j]))
        keep = new_keep
        prio = new_prio
    print(f"  scanned {seen:,} rows, kept {len(keep):,}")
    return keep


# ---------------------------------------------------------------------------
def rank_of(order_idx: np.ndarray, mask_true: np.ndarray) -> int | None:
    """1-based position of the first True in the ranked order, else None."""
    if not mask_true.any():
        return None
    pos = np.flatnonzero(mask_true[order_idx])
    return int(pos[0]) + 1


def bucket(m: float) -> str:
    if m < 300:
        return "<300"
    if m <= 500:
        return "300-500"
    return ">500"


def main():
    t0 = time.time()
    print("building candidate grid ...")
    G = build_grid()
    print(f"  grid {G['mass'].size:,} heavy-atom combos "
          f"(mass {G['mass'][0]:.3f}..{G['mass'][-1]:.1f})")

    print(f"sampling {N_ROWS:,} rows ...")
    rows = sample_rows(N_ROWS, SEED)

    adduct_cache: dict[str, object] = {}
    stats = Counter()
    recs = []  # per-row record for aggregation
    cand_sizes = []
    t_enum = 0.0

    for i, (_p, smi, add, mz, fcol) in enumerate(rows):
        stats["rows"] += 1
        if add not in adduct_cache:
            adduct_cache[add] = parse_adduct(add)
        parsed = adduct_cache[add]
        if parsed is None:
            stats["adduct_unparsed"] += 1
            continue
        if mz is None or not np.isfinite(mz) or not (50 < mz < 2000):
            stats["mz_out_of_range"] += 1
            continue
        Mneu = neutral_mass(float(mz), parsed)
        if Mneu is None or not (50 < Mneu < 1500):
            stats["neutral_out_of_range"] += 1
            continue
        truth = formula_counts(smi)
        if truth is None:
            stats["smiles_unparsed"] += 1
            continue
        extra = {e: c for e, c in truth.items() if e not in ELEMS and c > 0}
        if extra:
            stats["out_of_scope_elements"] += 1
            stats["scope_" + "".join(sorted(extra))] += 1
            continue
        stats["eligible"] += 1
        tk = key_of(truth)
        mz_theo = theory_mz(truth, parsed)

        t1 = time.time()
        cand = enumerate_one(G, Mneu, TOL_PPM)
        t_enum += time.time() - t1
        if cand is None:
            recs.append(dict(ok=False, M=Mneu, b=bucket(Mneu), n=0,
                             smi=smi, adduct=add, truth=tk, has_true=False,
                             mz_rec=float(mz), mz_theo=mz_theo, fcol=(fcol or "")))
            continue
        cand_sizes.append(int(cand["ppm"].size))

        is_true = np.ones(cand["ppm"].size, dtype=bool)
        for e in ELEMS:
            is_true &= (cand[e] == int(truth.get(e, 0)))

        rec = dict(M=Mneu, b=bucket(Mneu), n=int(cand["ppm"].size),
                   smi=smi, adduct=add, truth=tk, has_true=bool(is_true.any()),
                   mz_rec=float(mz), mz_theo=mz_theo, fcol=(fcol or ""))
        if is_true.any():
            rec["ppm_true"] = float(cand["ppm"][is_true][0])
            o_ppm = np.argsort(score_ppm(cand), kind="stable")
            o_hyb = np.argsort(score_hybrid(cand), kind="stable")
            rec["r_ppm"] = rank_of(o_ppm, is_true)
            rec["r_hyb"] = rank_of(o_hyb, is_true)
            rec["top_ppm"] = key_of({e: cand[e][o_ppm[0]] for e in ELEMS})
            rec["top_hyb"] = key_of({e: cand[e][o_hyb[0]] for e in ELEMS})
        recs.append(rec)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(rows)} rows  ({time.time()-t0:.0f}s)")

    # ---------------- alternative tolerances (cheap re-run on same rows) -----
    alt = {}
    scored = [r for r in recs if "truth" in r]
    for tp in TOL_PPM_ALT:
        hit = 0
        for r in scored:
            cand = enumerate_one(G, r["M"], tp)
            if cand is None:
                continue
            is_true = np.ones(cand["ppm"].size, dtype=bool)
            for j, e in enumerate(ELEMS):
                is_true &= (cand[e] == r["truth"][j])
            hit += int(is_true.any())
        alt[str(tp)] = dict(n=len(scored), recall=(hit / len(scored)) if scored else None)
        print(f"  tol {tp:>4} ppm  recall {_fmt(alt[str(tp)]['recall'])}")

    # ---------------- aggregate ---------------------------------------------
    def agg(sel, name):
        sub = [r for r in recs if r.get("b") == name] if name else recs
        n = len(sub)
        with_true = [r for r in sub if r.get("has_true")]
        no_cand = sum(1 for r in sub if r.get("ok") is False)
        d = dict(n_rows=n,
                 n_no_candidate=no_cand,
                 recall=(len(with_true) / n) if n else None)
        for rk in ("r_ppm", "r_hyb"):
            v = [r[rk] for r in with_true if rk in r]
            if v:
                a = np.array(v)
                d[f"{rk}_rank1"] = float((a == 1).mean())
                d[f"{rk}_top5"] = float((a <= 5).mean())
                d[f"{rk}_top10"] = float((a <= 10).mean())
                d[f"{rk}_median"] = float(np.median(a))
        if with_true:
            d["cand_per_row_median"] = float(np.median(
                [r["n"] for r in with_true if r.get("n")]))
        return d

    summary = dict(
        settings=dict(n_rows_requested=N_ROWS, tol_ppm=TOL_PPM,
                      rdbe=(0.0, RDBE_MAX), limits=LIM,
                      elements=list(ELEMS), seed=SEED,
                      rdkit=__import__("rdkit").__version__,
                      parquet=TRAIN),
        funnel=dict(stats),
        candidate_counts=dict(
            median=float(np.median(cand_sizes)) if cand_sizes else None,
            p90=float(np.percentile(cand_sizes, 90)) if cand_sizes else None,
            max=int(np.max(cand_sizes)) if cand_sizes else None,
            mean=float(np.mean(cand_sizes)) if cand_sizes else None),
        overall=agg(None, None),
        by_mass={b: agg(None, b) for b in ("<300", "300-500", ">500")},
        tolerance_sweep=alt,
        true_formula_ppm=_true_ppm(recs),
        miss_reasons=_miss_reasons(recs),
        formula_column_agreement=_formula_col_agreement(recs),
        elapsed_s=round(time.time() - t0, 1),
        enum_s=round(t_enum, 1),
    )
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    _print_report(summary)
    print(f"\nwrote {OUT}  ({summary['elapsed_s']}s)")
    return summary


def _true_ppm(recs):
    """Recorded precursor m/z vs the m/z implied by the true structure+adduct.

    This is the forward model check, and it explains the recall column: it is
    the adduct inversion that is being validated, and the precursor error that
    caps recall at a given tolerance.
    """
    v = np.array([abs((r["mz_rec"] - r["mz_theo"]) / r["mz_theo"] * 1e6)
                  for r in recs if r.get("mz_theo")])
    if v.size == 0:
        return None
    return dict(n=int(v.size),
                p50=float(np.percentile(v, 50)),
                p90=float(np.percentile(v, 90)),
                p95=float(np.percentile(v, 95)),
                p99=float(np.percentile(v, 99)),
                frac_within_3ppm=float((v <= 3.0).mean()),
                frac_within_5ppm=float((v <= 5.0).mean()),
                frac_within_10ppm=float((v <= 10.0).mean()),
                frac_gt_20ppm=float((v > 20.0).mean()))


def _miss_reasons(recs):
    """Why did a row whose true formula is within 3 ppm still fail to enumerate?

    Splits the recall loss into 'precursor m/z is off' vs 'my own element
    limits / RDBE bound threw the answer away' -- the second is fixable, the
    first is not.
    """
    out = Counter()
    for r in recs:
        if r.get("has_true"):
            continue
        th = r.get("mz_theo")
        if not th:
            out["no_truth"] += 1
            continue
        ppm = abs((r["mz_rec"] - th) / th * 1e6)
        if ppm > TOL_PPM:
            out["precursor_off"] += 1
            continue
        C, H, N, O, P, S, Cl = r["truth"]
        dbe = 1 + C - (H + Cl) / 2 + (N + P) / 2
        if H < 1:
            out["h_zero"] += 1
        elif not (0 <= dbe <= RDBE_MAX):
            out["rdbe_out_of_range"] += 1
        elif (N > LIM["N"][1] or O > LIM["O"][1] or P > LIM["P"][1]
              or S > LIM["S"][1] or Cl > LIM["Cl"][1] or C > LIM["C"][1]):
            out["beyond_element_limits"] += 1
        else:
            out["unexplained"] += 1
    return dict(out)


def _formula_col_agreement(recs):
    """How often the dataset's own molecular_formula matches the SMILES-derived
    one -- a cheap check that the crane's 'truth' is not a parsing artefact."""
    same = tot = 0
    for r in recs:
        if "truth" not in r:
            continue
        f = r["fcol"]
        if not f:
            continue
        cnt = {}
        for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", f):
            cnt[el] = cnt.get(el, 0) + (int(num) if num else 1)
        tot += 1
        same += int(key_of({e: cnt.get(e, 0) for e in ELEMS}) == r["truth"])
    return dict(n=tot, frac_same=(same / tot) if tot else None)


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _print_report(S):
    print("\n=== funnel ===")
    for k, v in S["funnel"].items():
        print(f"  {k:28s} {v:8d}")
    print("\n=== candidate list size (rows where truth was enumerable) ===")
    cc = S["candidate_counts"]
    print(f"  median {_fmt(cc['median'],1)}  mean {_fmt(cc['mean'],1)}  "
          f"p90 {_fmt(cc['p90'],1)}  max {cc['max']}")
    print("\n=== hit rates (truth formula in the 3 ppm candidate set) ===")
    hdr = f"{'bin':>8} {'n':>5} {'recall':>7} {'ppm r1':>7} {'ppm t5':>7} {'ppm t10':>8} {'hyb r1':>7} {'hyb t5':>7} {'hyb t10':>8} {'cand':>6}"
    print(hdr)
    for name, d in [("all", S["overall"])] + list(S["by_mass"].items()):
        print(f"{name:>8} {d['n_rows']:>5} {_fmt(d['recall']):>7} "
              f"{_fmt(d.get('r_ppm_rank1')):>7} {_fmt(d.get('r_ppm_top5')):>7} "
              f"{_fmt(d.get('r_ppm_top10')):>8} {_fmt(d.get('r_hyb_rank1')):>7} "
              f"{_fmt(d.get('r_hyb_top5')):>7} {_fmt(d.get('r_hyb_top10')):>8} "
              f"{_fmt(d.get('cand_per_row_median'),0):>6}")
    print("\n=== tolerance sweep (recall = truth formula present at all) ===")
    for tp, d in S["tolerance_sweep"].items():
        print(f"  {tp:>4} ppm  n={d['n']:>4}  recall {_fmt(d['recall'])}")
    tp_ = S.get("true_formula_ppm")
    if tp_:
        print(f"\nprecursor m/z, recorded vs structure+adduct (n={tp_['n']}): "
              f"p50 {_fmt(tp_['p50'],2)}  p90 {_fmt(tp_['p90'],2)}  "
              f"p95 {_fmt(tp_['p95'],2)}  p99 {_fmt(tp_['p99'],2)} ppm; "
              f"within 3 ppm {_fmt(tp_['frac_within_3ppm'])}  "
              f"within 5 {_fmt(tp_['frac_within_5ppm'])}  "
              f"within 10 {_fmt(tp_['frac_within_10ppm'])}  "
              f">20 ppm {_fmt(tp_['frac_gt_20ppm'])}")
    fc = S["formula_column_agreement"]
    mr = S.get("miss_reasons") or {}
    if mr:
        print("miss reasons:", ", ".join(f"{k}={v}" for k, v in mr.items()))
    print(f"\ndataset molecular_formula == SMILES-derived: {_fmt(fc['frac_same'])} "
          f"(n={fc['n']})")


if __name__ == "__main__":
    main()
