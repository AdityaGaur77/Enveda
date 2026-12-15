"""Peek 3: verify HANDOFF numbers on the 655 GL-covered subset + gl-alone; adduct/mode distribution."""
import json
import numpy as np

D = r"C:/Users/adity/Downloads/Enveda/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


for tag in ("stock", "ftA"):
    gl = json.load(open(f"{D}/scores_glacier_{tag}_bench_npc.json"))
    groups = []
    for m in bench:
        s = nn.get(m["mid"])
        if not s:
            continue
        gm = gl.get(m["mid"]) or {}
        if not gm:
            continue
        cs = [c for c in m["cands"] if c["key"] in s and c["smiles"] in gm]
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        g = dict(y=np.array([int(c["truth"]) for c in cs]),
                 sc=np.array([s[c["key"]][2] for c in cs], float),
                 gl=np.array([gm[c["smiles"]] for c in cs], float),
                 pop=np.array([c["pop"] for c in cs], float))
        groups.append(g)

    def mrr_of(groups, f):
        return float(np.mean([1.0 / (1 + int(np.sum(f(g) > f(g)[g["y"] == 1][0]))) for g in groups]))

    print(f"{tag}: n={len(groups)}  gl alone mrr {mrr_of(groups, lambda g: g['gl']):.3f}"
          f"  nn+gl+pop mrr {mrr_of(groups, lambda g: z(g['sc']) + z(g['gl']) + z(g['pop'])):.3f}")

# adduct / mode distribution (for the positive-only weak gate part)
from collections import Counter
adds, modes = Counter(), Counter()
for m in bench:
    for sp in m["spectra"]:
        adds[sp["adduct"]] += 1
        modes[sp.get("mode", "?")] += 1
print("\nadducts:", adds.most_common())
print("modes:", modes.most_common())
per_mol_pos = sum(1 for m in bench if all(sp.get("mode") == "positive" for sp in m["spectra"]))
print("mols all-positive:", per_mol_pos, "of", len(bench))
