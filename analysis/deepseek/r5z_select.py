"""Lens Z arm evaluation on bench_npc.

Per-molecule choice of which scorer to add to the base blend, using metadata
buckets chosen on the fit half only. Every rule is compared with (a) the best
fixed scorer and (b) a random-jitter control with the same lambda grid.

Conventions (match an_swap_main / an_gate / ideas3_dsv4f):
  base B = z(nn_best sc) + z(gl_ftA) + z(pop); GL missing -> molecule min, no GL -> 0.
  md5(mid) parity fit/test halves.
  metric = MRR@25 with tie-averaged ranks.
  arm    = B + lam * z(S(m)); lam grid chosen on fit.
  jitter = B + lam * z(gaussian noise); >=100 draws, lam chosen on fit per draw.
"""
import hashlib
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"
LAMS = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
N_JIT = 200


def load(n):
    return json.load(open(f"{D}/{n}"))


bench = json.load(open(f"{D}/bench_npc.json"))
gl_ft = load("scores_glacier_ftA_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json") for t in
      ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}

SC = ["nn_best", "nn_ctrl", "nn_synth", "sb_msgym_arom", "sb_msgym_kek", "sb_msnlib", "sb_sverse"]


def get(d, mid, c):
    if d is nn_best or d is nn_ctrl or d is nn_synth:
        v = d.get(mid, {}).get(c["key"])
        return v[2] if v else np.nan
    if d is gl_ft:
        return d.get(mid, {}).get(c["smiles"], np.nan)
    v = d.get(mid, {}).get(c["key"])
    return v[0] if v else np.nan


raw = {}
for name, d in [("nn_best", nn_best), ("nn_ctrl", nn_ctrl), ("nn_synth", nn_synth),
                ("sb_msgym_arom", sb["msgym_aromatic"]), ("sb_msgym_kek", sb["msgym_kekule"]),
                ("sb_msnlib", sb["msnlib"]), ("sb_sverse", sb["sverse"]), ("gl_ftA", gl_ft)]:
    raw[name] = d


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    out = np.zeros_like(v)
    mu, sd = v[ok].mean(), v[ok].std()
    out[ok] = (v[ok] - mu) / (sd + 1e-9)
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
    if not np.isfinite(s).any() or not np.isfinite(s[ti]):
        return 0.0
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0)
    r = ta_rank(s)[ti]
    return 0.0 if r > 25 else 1.0 / r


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
    ce_stepped = int(any(len(s.get("ce_ev") or []) > 1 for s in spec))
    glv = np.array([get(gl_ft, m["mid"], c) for c in cs])
    hasgl = np.isfinite(glv).any()
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    base = z(np.array([get(nn_best, m["mid"], c) for c in cs])) + z(glf) + z([c["pop"] for c in cs])
    sv = {}
    for name, d in raw.items():
        v = np.array([get(d, m["mid"], c) for c in cs])
        sv[name] = z(v)
    mols.append(dict(mid=m["mid"], h=half(m["mid"]), ti=ti, n=len(cs), mass=m["mass"],
                     pol=pol, ad=ad, n_spec=len(spec), ce_stepped=ce_stepped,
                     hasgl=int(hasgl), base=base, sv=sv,
                     base_mrr=mrr(base, ti)))

print(f"molecules {len(mols)}  fit {sum(x['h']=='fit' for x in mols)}  test {sum(x['h']=='test' for x in mols)}")
print(f"base MRR all {np.mean([x['base_mrr'] for x in mols]):.4f}  "
      f"GL-covered {np.mean([x['base_mrr'] for x in mols if x['hasgl']]):.4f}  "
      f"GL-absent {np.mean([x['base_mrr'] for x in mols if not x['hasgl']]):.4f}")

# ---- standalone scorer MRR per half
print("\nstandalone MRR by half:")
for s in SC + ["gl_ftA"]:
    fit = np.nanmean([mrr(m["sv"][s], m["ti"]) for m in mols if m["h"] == "fit"])
    tst = np.nanmean([mrr(m["sv"][s], m["ti"]) for m in mols if m["h"] == "test"])
    print(f"  {s:14s} fit {fit:.4f}  test {tst:.4f}")

# ---- bucket -> scorer maps chosen on FIT, evaluated on TEST
def rule_eval(keyfn, label):
    fit = [m for m in mols if m["h"] == "fit"]
    tst = [m for m in mols if m["h"] == "test"]
    gbest = max(SC, key=lambda s: np.nanmean([mrr(m["sv"][s], m["ti"]) for m in fit]))
    cmap = {}
    for b in sorted(set(keyfn(m) for m in fit), key=str):
        sub = [m for m in fit if keyfn(m) == b]
        if len(sub) < 30:
            cmap[b] = gbest
            continue
        cmap[b] = max(SC, key=lambda s: np.nanmean([mrr(m["sv"][s], m["ti"]) for m in sub]))
    vals_f = [mrr(m["sv"][cmap[keyfn(m)]], m["ti"]) for m in fit]
    vals_t = [mrr(m["sv"][cmap[keyfn(m)]], m["ti"]) for m in tst]
    fixed_f = [mrr(m["sv"][gbest], m["ti"]) for m in fit]
    fixed_t = [mrr(m["sv"][gbest], m["ti"]) for m in tst]
    print(f"\n[{label}] global best on fit = {gbest}")
    print("  map:", {str(k): v for k, v in cmap.items() if v != gbest or True})
    print(f"  chosen-scorer MRR  fit {np.mean(vals_f):.4f}  test {np.mean(vals_t):.4f}")
    print(f"  best-fixed MRR     fit {np.mean(fixed_f):.4f}  test {np.mean(fixed_t):.4f}")
    return cmap


rule_eval(lambda m: "all", "fixed (one bucket)")
rule_eval(lambda m: m["pol"], "mode")
rule_eval(lambda m: m["ad"], "adduct")
rule_eval(lambda m: m["n_spec"], "n_spec")
rule_eval(lambda m: (m["pol"], m["ad"]), "mode x adduct")
rule_eval(lambda m: (m["pol"], min(m["n_spec"], 3)), "mode x n_spec(3+)")
rule_eval(lambda m: (m["ad"], min(m["n_spec"], 3)), "adduct x n_spec(3+)")
rule_eval(lambda m: m["ce_stepped"], "ce_stepped")
rule_eval(lambda m: int(np.searchsorted(np.quantile([x["mass"] for x in mols], [.25, .5, .75]), m["mass"])), "mass quartile")
