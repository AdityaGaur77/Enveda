import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))
m = b[0]
for c in m["cands"][:6]:
    print(c["src"], round(c["sim"],3), round(c["pop"],2), c["key"], c["smiles"][:60])
print("sim by src:")
import collections
by = collections.defaultdict(list)
for mm in b:
    for c in mm["cands"]:
        by[c["src"]].append(c["sim"])
for k,v in by.items():
    print(k, len(v), np.percentile(v,[0,25,50,75,100]).round(3))
print("\nspectra of mol0:")
for s in m["spectra"]:
    print(s["adduct"], s["mode"], s["instrument"], "npeaks", len(s["mz"]), "prec", s["prec"], "ce", s["ce_ev"])
    print("  mz", [round(x,3) for x in s["mz"][:15]])
print("\ntruth formula", m["formula"], "mass", m["mass"])
