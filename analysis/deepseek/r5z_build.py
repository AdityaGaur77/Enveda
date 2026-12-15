"""Lens Z exploration: per-molecule scorer table on bench_npc with metadata."""
import json, os
import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"
OUT = f"{R}/analysis/deepseek/work"
bench = json.load(open(f"{D}/bench_npc.json"))

def load(n):
    return json.load(open(f"{D}/{n}"))

gl_ft = load("scores_glacier_ftA_bench_npc.json")
gl_st = load("scores_glacier_stock_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json")
      for t in ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}

def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)

def truth_rank(scores, y):
    """tie-averaged rank of the truth (1-based); inf if truth unscored."""
    s = np.asarray(scores, float)
    ti = np.where(np.asarray(y) == 1)[0]
    if len(ti) != 1 or not np.isfinite(s[ti[0]]):
        return np.inf
    t = s[ti[0]]
    better = np.sum(s > t)
    ties = np.sum(s == t) - 1
    return 1.0 + better + ties / 2.0

def nn_get(d, mid, key, idx):
    v = d.get(mid, {}).get(key)
    return v[idx] if v else np.nan

def gl_get(d, mid, smi):
    return d.get(mid, {}).get(smi, np.nan)

rows = []
for m in bench:
    mid = m["mid"]
    cs = m["cands"]
    y = np.array([int(c["truth"]) for c in cs])
    if y.sum() != 1:
        continue
    spec = m["spectra"]
    modes = set(s.get("mode") for s in spec)
    adducts = sorted(set(a for s in spec for a in ([s.get("adduct")] if isinstance(s.get("adduct"), str) else (s.get("adduct") or []))))
    n_spec = len(spec)
    ces = [c for s in spec for c in (s.get("ce_ev") or [])]
    ce_multi = max([len(s.get("ce_ev") or []) for s in spec] or [0])
    instruments = sorted(set(s.get("instrument") for s in spec))
    precs = [s.get("prec") for s in spec if s.get("prec")]
    rec = dict(mid=mid, n_cands=len(cs), mass=m["mass"], n_spec=n_spec,
               pol=("both" if len(modes) > 1 else ("pos" if "positive" in modes else "neg")),
               adducts=";".join(adducts), n_adduct=len(adducts),
               ce_nuniq=len(set(ces)), ce_max=max(ces) if ces else np.nan,
               ce_stepped=int(ce_multi > 1), instr=";".join(instruments),
               prec=np.mean(precs) if precs else np.nan)
    # library_max analog
    cos = np.array([nn_get(nn_best, mid, c["key"], 0) for c in cs], float)
    rec["libmax"] = float(np.nanmax(cos)) if np.isfinite(cos).any() else np.nan
    pop = np.array([c["pop"] for c in cs], float)
    rec["pop_z"] = float(z(pop).max())

    scorers = {
        "gl_ftA": lambda c: gl_get(gl_ft, mid, c["smiles"]),
        "gl_stock": lambda c: gl_get(gl_st, mid, c["smiles"]),
        "nn_best": lambda c: nn_get(nn_best, mid, c["key"], 2),
        "nn_ctrl": lambda c: nn_get(nn_ctrl, mid, c["key"], 2),
        "nn_synth": lambda c: nn_get(nn_synth, mid, c["key"], 2),
        "sb_msgym_arom": lambda c: nn_get(sb["msgym_aromatic"], mid, c["key"], 0),
        "sb_msgym_kek": lambda c: nn_get(sb["msgym_kekule"], mid, c["key"], 0),
        "sb_msnlib": lambda c: nn_get(sb["msnlib"], mid, c["key"], 0),
        "sb_sverse": lambda c: nn_get(sb["sverse"], mid, c["key"], 0),
    }
    for name, fn in scorers.items():
        v = np.array([fn(c) for c in cs], float)
        ok = np.isfinite(v)
        if ok.sum() >= 2 and y[ok].any():
            r = truth_rank(np.where(ok, v, -1e18), y)
            rec[name + "_rank"] = r
            rec[name + "_mrr"] = (1.0 / r) if r <= 25 else 0.0
        else:
            rec[name + "_rank"] = np.nan
            rec[name + "_mrr"] = np.nan
    rows.append(rec)

P = pd.DataFrame(rows)
P.to_csv(f"{OUT}/r5z_models.csv", index=False)
print("rows", len(P), "cols", len(P.columns))
print("\ncoverage / MRR per scorer:")
for name in ["gl_ftA", "gl_stock", "nn_best", "nn_ctrl", "nn_synth", "sb_msgym_arom", "sb_msgym_kek", "sb_msnlib", "sb_sverse"]:
    cov = P[name + "_mrr"].notna().sum()
    print(f"  {name:15s} cov {cov:4d}  MRR {P[name + '_mrr'].mean():.4f}  top1 {np.mean(P[name + '_rank'] == 1):.3f}")

print("\nmetadata counts:")
for k in ["pol", "n_spec", "n_adduct", "ce_stepped", "instr"]:
    print(" ", k, P[k].value_counts().to_dict())
print(" adducts:", P.adducts.value_counts().head(12).to_dict())
print(" ce_nuniq:", P.ce_nuniq.value_counts().to_dict())
