"""Lens Z diagnostic v2: on neural-overrules-leader events, overrule truth vs leader truth,
by metadata cell and by md5 half. This is the quantity a rank-1 swap decision needs."""
import json, hashlib
import numpy as np
import pandas as pd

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
    hasgl = int(np.isfinite(glv).any())
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
    nb = np.array([(nn_best.get(mid, {}).get(c["key"]) or [np.nan]*3)[2] for c in cs], float)
    pop = np.array([c["pop"] for c in cs], float)
    base = z(nb) + z(glf) + z(pop)
    lead = int(np.argmax(base))
    for name, (d, idx) in SC.items():
        v = np.array([(d.get(mid, {}).get(c["key"]) or [np.nan]*3)[idx] for c in cs], float)
        top = int(np.argmax(z(v)))
        if top == lead: continue
        rows.append(dict(mid=mid, h=half(mid), scorer=name, pol=pol, ad=ad, hasgl=hasgl,
                         over=int(top == ti), lead=int(lead == ti)))
P = pd.DataFrame(rows)
print("overrule events:", len(P), "unique molecules:", P.mid.nunique())

def tab(sel, by, label, minn=15):
    print(f"\n-- {label} --")
    g = sel.groupby(by, observed=True)
    print(f"  {'cell':22s}{'n':>5s}{'over':>6s}{'lead':>6s}{'net':>7s}{'prec':>6s}  fit(n,net,prec) test(n,net,prec)")
    for val, s in g:
        if len(s) < minn: continue
        f = s[s.h == "fit"]; t = s[s.h == "test"]
        def fmt(x):
            if len(x) < 8: return f"({len(x)},--,--)"
            return f"({len(x)},{x.over.mean()-x.lead.mean():+.2f},{x.over.mean():.2f})"
        print(f"  {str(val):22s}{len(s):5d}{s.over.sum():6d}{s.lead.sum():6d}{s.over.mean()-s.lead.mean():+7.3f}{s.over.mean():6.2f}  {fmt(f):18s} {fmt(t)}")

for sc in ["nn_ctrl", "nn_synth", "nn_best", "sb_sverse"]:
    S = P[P.scorer == sc]
    print(f"\n===== scorer {sc}: {len(S)} events, over {S.over.sum()}, lead {S.lead.sum()}, net {S.over.mean()-S.lead.mean():+.3f} =====")
    tab(S, "ad", "by adduct")
    tab(S, "pol", "by mode")
    tab(S, lambda s: s.hasgl, "by hasgl")
    tab(S, lambda s: (s.ad, s.hasgl), "adduct x hasgl", minn=25)
