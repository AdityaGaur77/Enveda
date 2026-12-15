"""Lens Z hard-overrule arm: promote a chosen scorer's top candidate to rank 1 (insert),
measured in MRR@25 units, against exact random-promotion expectation. No lambda, no ties."""
import hashlib
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))


def load(n):
    return json.load(open(f"{D}/{n}"))


gl_ft = load("scores_glacier_ftA_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json") for t in
      ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}
SRC = {"nn_best": (nn_best, 2), "nn_ctrl": (nn_ctrl, 2), "nn_synth": (nn_synth, 2),
       "sb_msgym_arom": (sb["msgym_aromatic"], 0), "sb_msgym_kek": (sb["msgym_kekule"], 0),
       "sb_msnlib": (sb["msnlib"], 0), "sb_sverse": (sb["sverse"], 0)}


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    out = np.zeros_like(v)
    out[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() + 1e-9)
    return out


def ta_rank(s):
    s = np.asarray(s, float)
    n = len(s)
    order = np.argsort(-s, kind="mergesort")
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def mrr(s, ti):
    s = np.asarray(s, float)
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0)
    r = ta_rank(s)[ti]
    return 0.0 if r > 25 else 1.0 / r


def promote(s, c):
    """insert candidate c at rank 1, others shift down"""
    out = s.copy()
    order = np.argsort(-s, kind="mergesort")
    rest = [i for i in order if i != c]
    out[c] = s[order[0]] + 1.0  # above everything
    return out


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


mols = []
for m in bench:
    cs = m["cands"]
    y = np.array([int(c["truth"]) for c in cs])
    if y.sum() != 1:
        continue
    ti = int(np.where(y == 1)[0][0])
    spec = m["spectra"]
    modes = set(s.get("mode") for s in spec)
    pol = "both" if len(modes) > 1 else ("pos" if "positive" in modes else "neg")
    ads = sorted(set(a for s in spec for a in ([s.get("adduct")] if isinstance(s.get("adduct"), str) else (s.get("adduct") or []))))
    ad = "[M+H]+" if ads == ["[M+H]+"] else "[M-H]-" if ads == ["[M-H]-"] else \
         "[M+NH4]+" if ads == ["[M+NH4]+"] else "mixed/other"
    glv = np.array([gl_ft.get(m["mid"], {}).get(c["smiles"], np.nan) for c in cs])
    hasgl = int(np.isfinite(glv).any())
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    base = z([(nn_best.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[2] for c in cs]) + z(glf) + z([c["pop"] for c in cs])
    tops = {}
    for name, (d, idx) in SRC.items():
        v = z([(d.get(m["mid"], {}).get(c["key"]) or [np.nan] * 3)[idx] for c in cs])
        tops[name] = int(np.argmax(v))
    r0 = ta_rank(base)[ti]
    # exact random-promotion expectation
    rand = []
    for c in range(len(cs)):
        if c == ti:
            rand.append(mrr(np.where(np.arange(len(cs)) == c, base.max() + 1, base), ti) - mrr(base, ti))
        else:
            s = base.copy()
            s[c] = base.max() + 1
            rand.append(mrr(s, ti) - mrr(base, ti))
    mols.append(dict(mid=m["mid"], h=half(m["mid"]), ti=ti, ad=ad, pol=pol, hasgl=hasgl,
                     base=base, tops=tops, r0=r0, base_mrr=mrr(base, ti), rand=np.mean(rand)))


def arm(ms, s, route=None):
    d = []
    for m in ms:
        if route and not route(m):
            d.append(0.0)
            continue
        d.append(mrr(promote(m["base"], m["tops"][s]), m["ti"]) - m["base_mrr"])
    return np.array(d)


for pop_name, sub in [("GL-blind", [m for m in mols if not m["hasgl"]]), ("all", mols)]:
    print(f"\n=== {pop_name} n={len(sub)} ===")
    for h in ["fit", "test"]:
        ms = [m for m in sub if m["h"] == h]
        print(f" {h} n={len(ms)} base {np.mean([m['base_mrr'] for m in ms]):.4f}  random-promo {np.mean([m['rand'] for m in ms]):+.4f}")
        for s in ["nn_ctrl", "nn_synth", "sb_sverse"]:
            for rname, route in [("all", None), ("NH4", lambda m: m["ad"] == "[M+NH4]+"), ("pos", lambda m: m["pol"] == "pos")]:
                d = arm(ms, s, route)
                n_act = sum(1 for m in ms if (route is None or route(m)))
                print(f"   {s:9s} {rname:4s}: {d.mean():+.4f}  (act {n_act:3d}, W/L {int((d>1e-9).sum())}/{int((d<-1e-9).sum())})")
