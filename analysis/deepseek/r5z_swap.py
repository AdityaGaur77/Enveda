"""Lens Z: value of letting a neural scorer overrule the base leader, by metadata.
bench_npc. W = overrule pick is truth, L = leader is truth (mutually exclusive)."""
import json, hashlib
import numpy as np, pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))

def load(n): return json.load(open(f"{D}/{n}"))
gl_ft = load("scores_glacier_ftA_bench_npc.json")
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
sb = {t: load(f"scores_neural_specbridge_{t}_npc.json") for t in ["msgym_aromatic", "msgym_kekule", "msnlib", "sverse"]}
SC = {"nn_best": (nn_best, 2), "nn_ctrl": (nn_ctrl, 2), "nn_synth": (nn_synth, 2),
      "sb_msgym_arom": (sb["msgym_aromatic"], 0), "sb_msgym_kek": (sb["msgym_kekule"], 0),
      "sb_msnlib": (sb["msnlib"], 0), "sb_sverse": (sb["sverse"], 0)}

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2: return np.zeros_like(v)
    out = np.zeros_like(v); out[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() + 1e-9); return out

def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"

rows = []
for m in bench:
    cs = m["cands"]; y = np.array([int(c["truth"]) for c in cs])
    if y.sum() != 1: continue
    ti = int(np.where(y == 1)[0][0]); mid = m["mid"]
    spec = m["spectra"]; modes = set(s.get("mode") for s in spec)
    pol = "both" if len(modes) > 1 else ("pos" if "positive" in modes else "neg")
    ads = sorted(set(a for s in spec for a in ([s.get("adduct")] if isinstance(s.get("adduct"), str) else (s.get("adduct") or []))))
    ad = "[M+H]+" if ads == ["[M+H]+"] else "[M-H]-" if ads == ["[M-H]-"] else "[M+NH4]+" if ads == ["[M+NH4]+"] else "mixed/other"
    glv = np.array([gl_ft.get(mid, {}).get(c["smiles"], np.nan) for c in cs], float)
    hasgl = np.isfinite(glv).any()
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    nb = np.array([(nn_best.get(mid, {}).get(c["key"]) or [np.nan]*3)[2] for c in cs], float)
    pop = np.array([c["pop"] for c in cs], float)
    base = z(nb) + z(glf) + z(pop)
    lead = int(np.argmax(base))
    rec = dict(mid=mid, h=half(mid), pol=pol, ad=ad, hasgl=int(hasgl), n_spec=len(spec), mass=m["mass"],
               lead_truth=int(lead == ti))
    for name, (d, idx) in SC.items():
        v = np.array([(d.get(mid, {}).get(c["key"]) or [np.nan]*3)[idx] for c in cs], float)
        top = int(np.argmax(z(v)))
        if top == lead: continue
        rec[name + "_W"] = int(top == ti)
        rec[name + "_L"] = int(lead == ti)
    rows.append(rec)
P = pd.DataFrame(rows).fillna(0)
P["massq"] = pd.qcut(P.mass, 4, labels=["Q1", "Q2", "Q3", "Q4"])

print(f"n {len(P)}  leader truth {P.lead_truth.mean():.3f}")
for grp, sel in [("ALL", P), ("GL-blind", P[P.hasgl == 0]), ("GL-covered", P[P.hasgl == 1])]:
    print(f"\n=== {grp} n={len(sel)} leader truth {sel.lead_truth.mean():.3f} ===")
    for col in ["pol", "ad", "n_spec", "massq"]:
        print(f"-- {col} --")
        for val, g in sel.groupby(col, observed=True):
            if len(g) < 30: continue
            cells = []
            for s in ["nn_ctrl", "nn_synth", "nn_best", "sb_sverse"]:
                W = int(g[s + "_W"].sum()); L = int(g[s + "_L"].sum())
                Wf = int(g.loc[g.h == "fit", s + "_W"].sum()); Lf = int(g.loc[g.h == "fit", s + "_L"].sum())
                Wt = int(g.loc[g.h == "test", s + "_W"].sum()); Lt = int(g.loc[g.h == "test", s + "_L"].sum())
                cells.append(f"{s[:8]} {W:2d}/{L:2d} n{W-L:+3d} f{Wf-Lf:+3d} t{Wt-Lt:+3d}")
            print(f"  {str(val):12s} n={len(g):4d} lead={g.lead_truth.mean():.2f} | " + " | ".join(cells))
