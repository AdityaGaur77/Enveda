import json, time, sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import iso_prop as ip

ip._init()
mols = json.load(open(ip.B + r"\bench.json"))
# pick a molecule with 31 candidates
m = next(x for x in mols if len(x["cands"]) == 31)
t0 = time.time()
r = ip.score_one(([c["smiles"] for c in m["cands"]],
                  [dict(mz=s["mz"], it=s["it"], adduct=s["adduct"], mode=s["mode"]) for s in m["spectra"]]))
dt = time.time() - t0
print("molecule", m["mid"], "formula", m["formula"], "cands", len(m["cands"]), "spec", len(m["spectra"]),
      "scored in %.2fs" % dt)
ti = next(i for i, c in enumerate(m["cands"]) if c["truth"])
vals = [(r[c["smiles"]][0], c["truth"], i) for i, c in enumerate(m["cands"])]
vals.sort(reverse=True)
print("top5 by prop:")
for v in vals[:5]:
    print("  ", round(v[0], 4), "truth" if v[1] else "", "idx", v[2])
print("truth value", r[m["cands"][ti]["smiles"]])
print("estimated total time for 1475 mols on 7 procs: %.0f s" % (dt * 1475 / 7))
# sanity: same-formula rivals, fragment count
import numpy as np
print("n distinct pred fragments", [r[c["smiles"]][1] for c in m["cands"][:5]])
