"""Peek at bench_npc + glacier score files structure."""
import json

D = r"C:/Users/adity/Downloads/Enveda/work/r1bench"
bench = json.load(open(f"{D}/bench_npc.json"))
print("bench type", type(bench), "len", len(bench))
m = bench[0]
print("mol keys:", sorted(m.keys()))
print("mid", m["mid"], "key", m.get("key"))
print("cands[0]:", m["cands"][0])
print("n cands:", [len(x["cands"]) for x in bench[:10]])
print("truths per mol:", [sum(c["truth"] for c in x["cands"]) for x in bench[:10]])

for tag in ("stock", "ftA"):
    s = json.load(open(f"{D}/scores_glacier_{tag}_bench_npc.json"))
    print(f"\n{tag}: len {len(s)}")
    k0 = next(iter(s))
    v0 = s[k0]
    print("mid", k0, "n smiles scored", len(v0))
    print("first items:", list(v0.items())[:2])

# coverage: how many bench mols have glacier scores, and how many cands per mol covered
for tag in ("stock", "ftA"):
    s = json.load(open(f"{D}/scores_glacier_{tag}_bench_npc.json"))
    cov = [sum(1 for c in m["cands"] if c["smiles"] in s.get(m["mid"], {})) for m in bench]
    have = [i for i, c in enumerate(cov) if c > 0]
    full = [i for i, c in enumerate(cov) if c == 31]
    print(f"{tag}: mols with >=1 gl score {len(have)}, with all-31 {len(full)}, mean cov {sum(cov)/len(cov):.1f}")
