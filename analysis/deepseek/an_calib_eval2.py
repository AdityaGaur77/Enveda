"""AN-CALIB step 5: the s13tan rule with PROXY calibrator stats (the deployable version).

Query-side gates (tan12, tan13) are unchanged (computable from the submitted list at test time).
The neighbour condition is rebuilt from the proxy lists (an_calib_proxy.json): a deployed-edge
neighbour whose PROXY top-1 is wrong with tan(proxy top-1, truth) >= t. This is what a shipped
cell could actually compute at test time (analog tier scan on library spectra; the fused pipeline
does not fit the budget).

Arms:
  px-t    swap(1,3) when tan12,tan13 >= t and a proxy-wrong near-copy-error neighbour exists
  px-both t fitted per stat type; cross rows: gate chosen on real stats, applied with proxy stats
  ablation: same rule with real-stats neighbour condition (an_calib_eval.py) for reference

Run: py -3.14 -X utf8 analysis/deepseek/an_calib_eval2.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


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


d = json.load(open(W / "an_calib_b.json", encoding="utf-8"))
px = {r["key"]: r for r in json.load(open(W / "an_calib_proxy.json", encoding="utf-8"))["rows"]}
by_key = {str(r["key"]): r for r in d["rows"]}

# fingerprints for tan13 (first 10 list rows)
_FP = {}
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fpof(s):
    if s not in _FP:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            _FP[s] = None
        else:
            Chem.RemoveStereochemistry(m)
            _FP[s] = GEN.GetFingerprint(m)
    return _FP[s]


mols = []
for r in d["rows"]:
    if r["status"] != "ok":
        continue
    smis = [str(x) for x in r["smiles25"]]
    t13 = None
    if len(smis) > 2 and fpof(smis[0]) is not None and fpof(smis[2]) is not None:
        t13 = DataStructs.TanimotoSimilarity(fpof(smis[0]), fpof(smis[2]))
    mols.append(dict(key=str(r["key"]), half=half(r["key"]), truth=int(r["truth_rank"]),
                     tan12=r.get("tan12"), tan13=t13,
                     edges=[(str(b), float(c)) for b, c in r.get("edges", [])]))

# neighbour proxy stats + real stats (rebuilt from the dump's per-neighbour rows)
for m in mols:
    pw, pt1t_max, rw, rt1t_max = 0, 0.0, 0, 0.0
    for b, c in m["edges"]:
        o = px.get(b)
        if o is not None and not o.get("error") and not o["p_r1_ok"] and o.get("p_tan1t") is not None:
            pw += 1
            pt1t_max = max(pt1t_max, float(o["p_tan1t"]))
        dr = by_key.get(b)
        if dr is not None and dr.get("truth_id") and int(dr["truth_rank"]) != 1 \
                and dr.get("tan1t") is not None:
            rw += 1
            rt1t_max = max(rt1t_max, float(dr["tan1t"]))
    m["nbr_pw"] = pw
    m["nbr_pt1t_max"] = pt1t_max
    m["nbr_rw"] = rw
    m["nbr_rt1t_max"] = rt1t_max

have = [m for m in mols if m["edges"]]
print("molecules", len(mols), "| with deployed-edge nbr", len(have),
      "| with >=1 proxy-wrong nbr", sum(1 for m in have if m["nbr_pw"] >= 1),
      "| with proxy near-copy-error nbr", sum(1 for m in have if m["nbr_pt1t_max"] >= 0.4))


def gate(m, stat, t):
    if stat == "real":
        return m["nbr_rw"] >= 1 and m["nbr_rt1t_max"] >= t
    if stat == "proxy":
        return m["nbr_pw"] >= 1 and m["nbr_pt1t_max"] >= t
    raise ValueError(stat)


def run(stat, t, pop):
    out, finfo = [], []
    for m in pop:
        t0 = m["truth"]
        f = gate(m, stat, t) and (m["tan12"] or 0) >= t and (m["tan13"] or 0) >= t
        nt = (4 - t0 if t0 in (1, 3) else t0) if f else t0
        out.append(nt)
        finfo.append((f, t0, nt))
    return out, finfo


def evaluate(stat, t, label=""):
    fit = [m for m in mols if m["half"] == "fit"]
    test = [m for m in mols if m["half"] == "test"]
    rf, ff = run(stat, t, fit)
    d_fit = mrr25(rf) - mrr25([m["truth"] for m in fit])
    res = dict(stat=stat, t=t, label=label, d_fit=round(d_fit, 5),
               fit_fired=sum(1 for f, a, b in ff if f),
               fit_w=sum(1 for f, a, b in ff if f and b < a),
               fit_l=sum(1 for f, a, b in ff if f and b > a))
    for tag, pop, seed in (("test", test, 0), ("full", mols, 1)):
        rt, ft = run(stat, t, pop)
        va = [1 / x if 1 <= x <= 25 else 0 for x in rt]
        vb = [1 / x if 1 <= x <= 25 else 0 for x in [m["truth"] for m in pop]]
        dv, lo, hi = boot_paired(va, vb, seed=seed)
        res[tag] = dict(d=round(dv, 5), lo=round(lo, 5), hi=round(hi, 5),
                        fired=sum(1 for f, a, b in ft if f),
                        wins=sum(1 for f, a, b in ft if f and b < a),
                        losses=sum(1 for f, a, b in ft if f and b > a),
                        ties=sum(1 for f, a, b in ft if f and b == a))
    return res


rows = []
for stat in ("real", "proxy"):
    for t in (0.4, 0.5, 0.6):
        r = evaluate(stat, t, f"swap(1,3) tan12,tan13,nbr({stat})_t1t>={t}")
        rows.append(r)
        print("%-5s t=%.1f  fit %+0.5f (%df %dW/%dL) | test %+0.5f [%+0.5f,%+0.5f] %dW/%dL/%dT %df | "
              "full %+0.5f [%+0.5f,%+0.5f] %dW/%dL %df"
              % (stat, t, r["d_fit"], r["fit_fired"], r["fit_w"], r["fit_l"],
                 r["test"]["d"], r["test"]["lo"], r["test"]["hi"], r["test"]["wins"],
                 r["test"]["losses"], r["test"]["ties"], r["test"]["fired"],
                 r["full"]["d"], r["full"]["lo"], r["full"]["hi"], r["full"]["wins"],
                 r["full"]["losses"], r["full"]["fired"]))
(W / "an_calib_eval2.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
print("saved", W / "an_calib_eval2.json")
