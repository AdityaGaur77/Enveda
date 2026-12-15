"""AN-CALIB step 3: rule evaluation — rank-1 swaps and the neighbour-calibrated 2<->3 rule.

Bench: work/an_calib_b.json (348 dumped SIM rows; rule population = 307 with the shipped overlay).
Neighbour relations are rebuilt here from the dump's own rows + edge lists (leave-one-out is
structural: no self edges; neighbours whose truth metric equals the query's were already dropped by
the dump). Split = md5(key) parity (an_hedge convention), gates fitted on the fit half by MRR@25,
applied frozen to the test half, paired bootstrap 95 % CI (4,000 draws). Fired rows decomposed into
wins / losses / ties.

Rank-1 family (swap merged rank 1 with rank k; wins vs losses counted):
  s12-err   k=2, gate nbr_err >= g, edge_n >= k          (the literal "swap r1/r2" reading)
  s13-err   k=3, gate nbr_err >= g, edge_n >= k          (r1 vs the pipeline's own #2)
  s13-tan   k=3, gate tan12 >= t and tan13 >= t and a wrong neighbour with tan1t >= t
  s13-or    k=3, gate s13-err OR s13-tan
Rank-2/3 family (rank 1 never moves; an_hedge's mechanism, neighbour-calibrated extension):
  x23       swap(2,3) when lo <= tan12 < 0.55 and evidence E in
            {none (control), any_wrong, err>=g, t3>=1, t3>=1&err>=g}
  hedge     an_hedge's shipped arm re-measured (swap 2 with first different in 3-10, tan12 >= 0.55)
  union     hedge OR best x23 extension

Run: py -3.14 -X utf8 analysis/deepseek/an_calib_eval.py
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
TAU_DEPLOYED = 0.60
_FP = {}


def fps(smiles_list):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    if "gen" not in _FP:
        RDLogger.DisableLog("rdApp.*")
        _FP["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _FP["Chem"] = Chem
    out = {}
    for s in smiles_list:
        if s in out:
            continue
        m = _FP["Chem"].MolFromSmiles(str(s))
        if m is None:
            out[s] = None
            continue
        _FP["Chem"].RemoveStereochemistry(m)
        out[s] = _FP["gen"].GetFingerprint(m)
    return out


def half(key):
    return "fit" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "test"


def mrr25(ranks):
    r = np.asarray(ranks, float)
    return float(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean())


def boot_paired(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


# ---------- load + rebuild neighbour aggregates ----------
d = json.load(open(W / "an_calib_b.json", encoding="utf-8"))
by_key = {str(r["key"]): r for r in d["rows"]}
pool = sorted({s for r in d["rows"] for s in r["smiles25"][:10]})
F = fps(pool)
from rdkit import DataStructs


def tw(i, j, smis):
    a, b = F.get(smis[i]), F.get(smis[j])
    if a is None or b is None:
        return None
    return DataStructs.TanimotoSimilarity(a, b)


mols = []
for r in d["rows"]:
    if r["status"] != "ok":
        continue
    smis = [str(x) for x in r["smiles25"]]
    tans = {(i, j): tw(i, j, smis) for i in range(min(10, len(smis))) for j in range(i + 1, min(10, len(smis)))}
    mols.append(dict(key=str(r["key"]), half=half(r["key"]), truth=int(r["truth_rank"]),
                     truth_id=r.get("truth_id"), smis=smis,
                     tan12=r.get("tan12"), tan1t=r.get("tan1t"),
                     tan13=tans.get((0, 2)), tans=tans,
                     top1_cos=float(r.get("top1_cos", 0.0)),
                     e12=r.get("e12"), edge_n=int(r["edge_n"]),
                     edges=[(str(b), float(c)) for b, c in r.get("edges", [])]))
for m in mols:
    nw, n_t3, n_t23, wcos_sum, wcos_wrong = 0, 0, 0, 0.0, 0.0
    t1t_list = []
    for b, c in m["edges"]:
        o = by_key.get(b)
        if o is None or not o.get("truth_id"):
            continue
        tr = int(o["truth_rank"])
        w4 = c ** 4
        if tr != 1:
            nw += 1
            n_t3 += (tr == 3)
            n_t23 += (2 <= tr <= 3)
            wcos_wrong += w4
            if o.get("tan1t") is not None:
                t1t_list.append(float(o["tan1t"]))
        wcos_sum += w4
    m["nbr_n"] = len(m["edges"])
    m["nbr_wrong"] = nw
    m["nbr_err"] = round(nw / m["nbr_n"], 4) if m["nbr_n"] else None
    m["nbr_err_w"] = round(wcos_wrong / wcos_sum, 4) if wcos_sum > 0 else None
    m["nbr_t3"] = n_t3
    m["nbr_t23"] = n_t23
    m["nbr_t1t_max"] = max(t1t_list, default=0.0)
print("molecules", len(mols), "| fit", sum(1 for m in mols if m["half"] == "fit"),
      "test", sum(1 for m in mols if m["half"] == "test"))
print("truth dist (0=absent):", {k: sum(1 for m in mols if m["truth"] == k) for k in (0, 1, 2, 3, 4)})
print("with >=1 deployed-edge nbr:", sum(1 for m in mols if m["edge_n"] >= 1),
      "| with >=1 wrong nbr:", sum(1 for m in mols if m["nbr_wrong"] >= 1),
      "| with nbr_t3>=1:", sum(1 for m in mols if m["nbr_t3"] >= 1))

# ---------- descriptive transfer (M2) ----------
have = [m for m in mols if m["nbr_wrong"] >= 1]
base_rep = sum(1 for m in mols if (m["tan12"] or 0) >= 0.5) / len(mols)
rep = sum(1 for m in have if (m["tan12"] or 0) >= 0.5) / len(have)
strong = [m for m in have if m["nbr_t1t_max"] >= 0.5]
rep_strong = sum(1 for m in strong if (m["tan12"] or 0) >= 0.5) / len(strong) if strong else float("nan")
print("\nM2 repetition: P(tan12>=0.5) base=%.3f | among queries with a wrong nbr=%.3f | "
      "among queries whose wrong nbr had tan1t>=0.5 (n=%d)=%.3f" % (base_rep, rep, len(strong), rep_strong))
ed = [m for m in have if m["nbr_t3"] >= 1]
print("M1 echo-transfer: P(truth@3) base=%.3f | among nbr_t3>=1 (n=%d)=%.3f | among them P(truth@1)=%.3f"
      % (sum(1 for m in mols if m["truth"] == 3) / len(mols), len(ed),
         sum(1 for m in ed if m["truth"] == 3) / len(ed) if ed else float("nan"),
         sum(1 for m in ed if m["truth"] == 1) / len(ed) if ed else float("nan")))

# ---------- rule machinery ----------
def fire(m, name, p):
    """-> fired bool"""
    if name == "s12err":
        return m["edge_n"] >= p["k"] and m["nbr_err"] is not None and m["nbr_err"] >= p["g"]
    if name == "s13err":
        return m["edge_n"] >= p["k"] and m["nbr_err"] is not None and m["nbr_err"] >= p["g"]
    if name == "s13tan":
        return (m["edge_n"] >= 1 and m["nbr_wrong"] >= 1 and m["nbr_t1t_max"] >= p["t"]
                and (m["tan12"] or 0) >= p["t"] and (m["tan13"] or 0) >= p["t"])
    if name == "s13own":
        return ((m["tan12"] or 0) >= p["t"] and (m["tan13"] or 0) >= p["t"])
    if name == "s13only13":
        return (m["tan13"] or 0) >= p["t"]
    if name == "s13or":
        return fire(m, "s13err", p) or fire(m, "s13tan", p)
    if name == "x23":
        g = (m["tan12"] is not None and p["lo"] <= m["tan12"] < p.get("hi", 0.55))
        e = p.get("e", "none")
        if e == "any_wrong":
            g = g and m["nbr_wrong"] >= 1
        elif e == "err":
            g = g and m["nbr_err"] is not None and m["nbr_err"] >= p["g"]
        elif e == "t3":
            g = g and m["nbr_t3"] >= 1
        elif e == "t3err":
            g = g and m["nbr_t3"] >= 1 and m["nbr_err"] is not None and m["nbr_err"] >= p["g"]
        elif e == "t23":
            g = g and m["nbr_t23"] >= 1
        return g
    if name == "hedge":
        if (m["tan12"] or 0) < p["tau"]:
            return False
        n = len(m["smis"])
        return any(v is not None and v < p["delta"]
                   for v in (m["tans"].get((0, j)) for j in range(2, min(10, n))))
    raise ValueError(name)


def new_truth(name, p, m, t):
    """Truth's metric rank after the rule, given shipped rank t."""
    if name in ("s12err",):
        return 3 - t if t in (1, 2) else t
    if name in ("s13err", "s13tan", "s13or", "s13own", "s13only13"):
        return 4 - t if t in (1, 3) else t
    if name == "x23":
        return 5 - t if t in (2, 3) else t
    if name == "hedge":
        # an_hedge h2swap: exchange output rank 2 (0-based 1) with the first candidate in output
        # ranks 3-10 (0-based 2..9) whose Tanimoto to r1 < delta (output positions, not kinds).
        n = len(m["smis"])
        src = None
        for j in range(2, min(10, n)):
            v = m["tans"].get((0, j))
            if v is not None and v < p["delta"]:
                src = j
                break
        if src is None:
            return t
        if t == 2:
            return src + 1
        if t == src + 1:
            return 2
        return t
    raise ValueError(name)


def ranks_for(name, p, pop):
    out, finfo = [], []
    for m in pop:
        t = m["truth"]
        f = fire(m, name, p)
        nt = new_truth(name, p, m, t) if f else t
        out.append(nt)
        finfo.append((f, t, nt))
    return out, finfo


def evaluate(name, p, label=""):
    fit = [m for m in mols if m["half"] == "fit"]
    test = [m for m in mols if m["half"] == "test"]
    rf, ff = ranks_for(name, p, fit)
    d_fit = mrr25(rf) - mrr25([m["truth"] for m in fit])
    res = dict(name=name, p=p, label=label, d_fit=round(d_fit, 5),
               fit_fired=sum(1 for f, t, n in ff if f),
               fit_w=sum(1 for f, t, n in ff if f and n < t),
               fit_l=sum(1 for f, t, n in ff if f and n > t))
    for tag, pop, seed in (("test", test, 0), ("full", mols, 1)):
        rt, ft = ranks_for(name, p, pop)
        va = [1 / x if 1 <= x <= 25 else 0 for x in rt]
        vb = [1 / x if 1 <= x <= 25 else 0 for x in [m["truth"] for m in pop]]
        dv, lo, hi = boot_paired(va, vb, seed=seed)
        res[tag] = dict(d=round(dv, 5), lo=round(lo, 5), hi=round(hi, 5),
                        fired=sum(1 for f, t, n in ft if f),
                        wins=sum(1 for f, t, n in ft if f and n < t),
                        losses=sum(1 for f, t, n in ft if f and n > t),
                        ties=sum(1 for f, t, n in ft if f and n == t))
    return res


def show(res):
    t, f = res["test"], res["full"]
    print("%-9s %-38s fit %+.5f (%d fired %dW/%dL) | test %+0.5f [%+0.5f,%+0.5f] %dW/%dL/%dT/%df | "
          "full %+0.5f [%+0.5f,%+0.5f] %dW/%dL/%df"
          % (res["name"], res["label"], res["d_fit"], res["fit_fired"], res["fit_w"], res["fit_l"],
             t["d"], t["lo"], t["hi"], t["wins"], t["losses"], t["ties"], t["fired"],
             f["d"], f["lo"], f["hi"], f["wins"], f["losses"], f["fired"]))


if __name__ == "__main__":
    out = []
    print("\n===== rank-1 family (swap merged 1 <-> k); every fired row risks a loss =====")
    for g, k in itertools.product((0.34, 0.5, 0.67, 1.0), (1, 2)):
        for nm, lbl in (("s12err", f"swap(1,2) err>={g} k>={k}"), ("s13err", f"swap(1,3) err>={g} k>={k}")):
            r = evaluate(nm, dict(g=g, k=k), lbl)
            out.append(r)
            show(r)
    for t in (0.4, 0.5, 0.6):
        r = evaluate("s13tan", dict(t=t), f"swap(1,3) tan12,tan13,nbr_t1t>={t}")
        out.append(r)
        show(r)
    # ablations: is the neighbour condition doing any work, or is it tan12/tan13 alone?
    for t in (0.4, 0.5, 0.6):
        r = evaluate("s13own", dict(t=t), f"swap(1,3) tan12,tan13>={t} NO neighbours")
        out.append(r)
        show(r)
    for t in (0.4, 0.5, 0.6):
        r = evaluate("s13only13", dict(t=t), f"swap(1,3) tan13>={t} only, NO neighbours")
        out.append(r)
        show(r)
    print("\n===== rank-2/3 family (rank 1 never moves) =====")
    for lo in (0.0, 0.30, 0.40, 0.45, 0.50):
        r = evaluate("x23", dict(lo=lo, hi=0.55, e="none"), f"swap(2,3) tan12 in [{lo},0.55) control")
        out.append(r)
        show(r)
    for e, g in itertools.product(("any_wrong", "err", "t3", "t3err", "t23"), (0.34, 0.5)):
        if e in ("any_wrong", "t3", "t23") and g != 0.34:
            continue
        for lo in (0.0, 0.30, 0.40):
            r = evaluate("x23", dict(lo=lo, hi=0.55, e=e, g=g), f"swap(2,3) [{lo},0.55)+{e}" + (f">={g}" if e in ("err", "t3err") else ""))
            out.append(r)
            show(r)
    print("\nhigher-tan side (overlap with shipped hedge, for completeness):")
    for lo in (0.55,):
        for hi in (0.70, 1.01):
            r = evaluate("x23", dict(lo=lo, hi=hi, e="none"), f"swap(2,3) tan12 in [{lo},{hi}) control")
            out.append(r)
            show(r)

    print("\n===== continuity with an_hedge + union =====")
    r = evaluate("hedge", dict(tau=0.55, delta=0.50), "hedge arm (an_hedge h2swap, tau=0.55, delta=0.5)")
    out.append(r)
    show(r)
    r = evaluate("hedge", dict(tau=0.40, delta=0.50), "hedge arm at tau=0.40 (sensitivity)")
    out.append(r)
    show(r)
    # union: hedge (tau=0.55) OR the best x23 extension -- evaluated as a combined arm via a wrapper
    def evaluate_union(p1, p2):
        fit = [m for m in mols if m["half"] == "fit"]
        test = [m for m in mols if m["half"] == "test"]

        def run(pop, seed):
            nt, ft = [], []
            for m in pop:
                t = m["truth"]
                f1 = fire(m, "hedge", p1)
                n1 = new_truth("hedge", p1, m, t) if f1 else t
                f2 = (not f1) and fire(m, "x23", p2)
                n2 = new_truth("x23", p2, m, t) if f2 else t
                fired, newt = (f1 or f2), (n1 if f1 else n2)
                nt.append(newt)
                ft.append((fired, t, newt))
            va = [1 / x if 1 <= x <= 25 else 0 for x in nt]
            vb = [1 / x if 1 <= x <= 25 else 0 for x in [m["truth"] for m in pop]]
            dv, lo, hi = boot_paired(va, vb, seed=seed)
            return nt, ft, dict(d=round(dv, 5), lo=round(lo, 5), hi=round(hi, 5),
                                fired=sum(1 for f, t, n in ft if f),
                                wins=sum(1 for f, t, n in ft if f and n < t),
                                losses=sum(1 for f, t, n in ft if f and n > t),
                                ties=sum(1 for f, t, n in ft if f and n == t))
        rf, ff, _ = run(fit, 0)
        d_fit = mrr25(rf) - mrr25([m["truth"] for m in fit])
        res = dict(name="union", p=dict(hedge=p1, x23=p2), label="hedge(0.55) OR " + p2.get("e", "?"),
                   d_fit=round(d_fit, 5), fit_fired=sum(1 for f, t, n in ff if f),
                   fit_w=sum(1 for f, t, n in ff if f and n < t),
                   fit_l=sum(1 for f, t, n in ff if f and n > t),
                   test=run(test, 0)[2], full=run(mols, 1)[2])
        return res

    for p2 in (dict(lo=0.0, hi=0.55, e="t3"), dict(lo=0.30, hi=0.55, e="t3"),
               dict(lo=0.0, hi=0.55, e="t3err", g=0.5)):
        r = evaluate_union(dict(tau=0.55, delta=0.50), p2)
        out.append(r)
        show(r)

    (W / "an_calib_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved", W / "an_calib_eval.json")
