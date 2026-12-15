import json, os
B = r"C:\Users\adity\Downloads\Enveda\work\isobench"
mols = json.load(open(f"{B}/bench.json"))
print("molecules", len(mols))
m = mols[0]
print("keys", list(m.keys()))
print("mid", m["mid"], "formula", m["formula"], "mass", round(m["mass"], 3))
print("n cands", len(m["cands"]), "truth idx", [i for i, c in enumerate(m["cands"]) if c["truth"]])
print("cand0", m["cands"][0])
print("n spectra", len(m["spectra"]))
for s in m["spectra"]:
    print("  spec", s["adduct"], s["mode"], s["instrument"], "prec", round(s["prec"], 4), "ce", s["ce_ev"], "npk", len(s["mz"]))
from collections import Counter
print("cands per mol", Counter(len(x["cands"]) for x in mols).most_common(6))
print("spectra per mol", Counter(len(x["spectra"]) for x in mols).most_common(6))
print("modes per mol", Counter(tuple(sorted({s["mode"] for s in x["spectra"]})) for x in mols).most_common(5))
print("libs", Counter(x["lib"] for x in mols))
S = json.load(open(f"{B}/scores_metfrag.json"))
print("score groups", list(S.keys()))
k0 = list(S["metfrag"])[0]
print("example", k0, list(S["metfrag"][k0].items())[:2])
