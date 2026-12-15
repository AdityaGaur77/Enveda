"""Lens Z: is the metadata effect base-robust? Override value under several bases, GL-blind."""
import json, hashlib
import numpy as np, pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))

def load(n): return json.load(open(f"{D}/{n}"))
nn_best = load("scores_neural_best_validation_model_npc.json")
nn_ctrl = load("scores_neural_control_npc.json")
nn_synth = load("scores_neural_synth_npc.json")
gl_ft = load("scores_glacier_ftA_bench_npc.json")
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
    if np.isfinite(glv).any(): continue
    pop = np.array([c["pop"] for c in cs], float)
    sv = {s: z([(d.get(mid, {}).get(c["key"]) or [np.nan]*3)[idx] for c in cs]) for s, (d, idx) in SC.items()}
    rows.append(dict(mid=mid, h=half(mid), pol=pol, ad=ad, n_spec=len(spec), mass=m["mass"],
                     ti=ti, pop=z(pop), **{s: sv[s] for s in SC}))
M = rows
print("GL-blind", len(M))
print("[M+NH4]+ overlap: massQ4", sum(1 for r in M if r["ad"] == "[M+NH4]+" and r["mass"] >= np.median([x["mass"] for x in M])),
      " n_spec1", sum(1 for r in M if r["ad"] == "[M+NH4]+" and r["n_spec"] == 1),
      " pos", sum(1 for r in M if r["ad"] == "[M+NH4]+" and r["pol"] == "pos"))
print("[M-H]- overlap: neg", sum(1 for r in M if r["ad"] == "[M-H]-" and r["pol"] == "neg"),
      " n_spec4", sum(1 for r in M if r["ad"] == "[M-H]-" and r["n_spec"] == 4))

def net(baser, s, group):
    lead = np.argmax(baser)
    top = np.argmax(group[s])
    if top == lead: return 0
    ti = group["ti"]
    return int(top == ti) - int(lead == ti)

BASES = {
    "nn_best": lambda r: r["nn_best"] + r["pop"],
    "nn_ctrl": lambda r: r["nn_ctrl"] + r["pop"],
    "nn_synth": lambda r: r["nn_synth"] + r["pop"],
    "sverse": lambda r: r["sb_sverse"] + r["pop"],
    "mean7": lambda r: np.mean([r[s] for s in SC], axis=0) + r["pop"],
    "ctrl+sverse": lambda r: r["nn_ctrl"] + r["sb_sverse"] + r["pop"],
}
for bname, bf in BASES.items():
    print(f"\n=== base {bname} ===")
    print(f"  {'bucket':10s}{'n':>5s}{'lead':>6s} " + "".join(f"{s[:9]:>12s}" for s in SC))
    for col, vals in [("ad", ["[M+NH4]+", "[M-H]-"]), ("pol", ["pos", "neg"]), ("n_spec", [1, 4])]:
        for val in vals:
            g = [r for r in M if r[col] == val]
            if len(g) < 30: continue
            base = [bf(r) for r in g]
            lead = np.mean([np.argmax(base[i]) == g[i]["ti"] for i in range(len(g))])
            cells = []
            for s in SC:
                nn_ = sum(net(base[i], s, g[i]) for i in range(len(g)))
                nf = sum(net(base[i], s, g[i]) for i in range(len(g)) if g[i]["h"] == "fit")
                nt = sum(net(base[i], s, g[i]) for i in range(len(g)) if g[i]["h"] == "test")
                cells.append(f"{nn_:+3d} f{nf:+3d} t{nt:+3d}")
            print(f"  {str(val):10s}{len(g):5d}{lead:6.2f} " + "".join(f"{c:>12s}" for c in cells))
