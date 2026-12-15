"""Peek 2: bench spectra fields (polarity?), lib/build info."""
import json

D = r"C:/Users/adity/Downloads/Enveda/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))
m = bench[0]
sp = m["spectra"]
print("spectra type:", type(sp), "len", len(sp) if hasattr(sp, "__len__") else "")
if isinstance(sp, list):
    print("spectra[0]:", json.dumps(sp[0])[:400] if not isinstance(sp[0], dict) else {k: (str(v)[:80]) for k, v in sp[0].items()})
elif isinstance(sp, dict):
    print("spectra keys:", list(sp.keys()))
    for k, v in sp.items():
        print(" ", k, str(v)[:200])

# lib distribution
from collections import Counter
print("\nlib:", Counter(x["lib"] for x in bench).most_common())
print("mass range:", min(x["mass"] for x in bench), max(x["mass"] for x in bench))
print("keys unique:", len({x["key"] for x in bench}))

# candidate src values
srcs = Counter(c["src"] for x in bench for c in x["cands"])
print("cand srcs:", srcs)
# pop stats for truth vs rivals
import numpy as np
tp = [c["pop"] for x in bench for c in x["cands"] if c["truth"]]
rp = [c["pop"] for x in bench for c in x["cands"] if not c["truth"]]
print(f"pop truth median {np.median(tp):.3f}, rivals median {np.median(rp):.3f}")
