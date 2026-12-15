"""Lens Z diagnostic: when a neural scorer overrules the base leader, is it right?
And does metadata change that precision? bench_npc, GL-blind and GL-covered shown."""
import json, hashlib
import numpy as np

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
    rec = dict(mid=mid, h=half(mid), pol=pol, ad=ad, hasgl=int(hasgl), n_spec=len(spec),
               mass=m["mass"], libmax=float(np.nanmax([(nn_best.get(mid, {}).get(c["key"]) or [np.nan])[0] for c in cs])),
               lead_truth=int(lead == ti))
    for name, (d, idx) in SC.items():
        v = np.array([(d.get(mid, {}).get(c["key"]) or [np.nan]*3)[idx] for c in cs], float)
        zv = z(v); top = int(np.argmax(zv))
        rec[name + "_dis"] = int(top != lead)
        rec[name + "_dis_truth"] = int(top != lead and top == ti)
    rows.append(rec)

import pandas as pd
P = pd.DataFrame(rows)
print(f"n {len(P)}  base leader truth rate {P.lead_truth.mean():.3f}  GL-covered {P.hasgl.sum()}")
for grp, sel in [("ALL", P), ("GL-blind", P[P.hasgl == 0]), ("GL-covered", P[P.hasgl == 1])]:
    print(f"\n=== {grp} (n={len(sel)}) disagreement precision ===")
    print(f"  {'scorer':14s} {'fires':>5s} {'truth':>5s} {'prec':>5s} | " + " ".join(f"{b:>13s}" for b in ["pos", "neg", "both", "[M+H]+", "[M-H]-", "[M+NH4]+"]))
    for name in SC:
        f = sel[name + "_dis"] == 1
        w = sel[name + "_dis_truth"] == 1
        prec = w.sum() / max(f.sum(), 1)
        cells = []
        for b, col in [("pos", "pol"), ("neg", "pol"), ("both", "pol"), ("[M+H]+", "ad"), ("[M-H]-", "ad"), ("[M+NH4]+", "ad")]:
            sub = sel[sel[col] == b]
            ff = sub[name + "_dis"] == 1; ww = sub[name + "_dis_truth"] == 1
            cells.append(f"{ww.sum():3d}/{ff.sum():3d}={'--' if ff.sum() < 8 else f'{ww.sum()/ff.sum():.2f}'}")
        print(f"  {name:14s} {f.sum():5d} {w.sum():5d} {prec:5.2f} | " + " ".join(f"{c:>13s}" for c in cells))
