"""Probe bench_npc.json structure + pop distribution."""
import json

D = r"C:/Users/adity/Downloads/Enveda/work/r1bench"
bench = json.load(open(D + "/bench_npc.json"))
print("molecules:", len(bench))
m = bench[0]
print("keys:", list(m.keys()))
print("spectra[0]:", m["spectra"][0] if m.get("spectra") else None)
c = m["cands"][0]
print("cand keys:", list(c.keys()))
print("cand example:", {k: c[k] for k in c if k != "smiles"})
pops = [c2["pop"] for mm in bench for c2 in mm["cands"]]
import numpy as np
pops = np.array(pops, float)
print("pop: n", len(pops), "zeros", int((pops == 0).sum()), "median", np.median(pops), "q90", np.quantile(pops, 0.9))
truths = sum(1 for mm in bench for c2 in mm["cands"] if c2.get("truth"))
print("truth rows:", truths)
