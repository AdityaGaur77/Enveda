import json

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
ice, gl = [], []
n = {}
for tag in ("r5", "r5x", "r8"):
    i = json.load(open(W + f"brsig_ice_in_{tag}.json"))
    g = json.load(open(W + f"brsig_gl_in_{tag}.json"))
    assert [m["mid"] for m in i] == [m["mid"] for m in g]
    ice += i
    gl += g
    n[tag] = len(i)
print("merged", n, "ice spectra rows", sum(len(m["spectra"]) for m in ice))
json.dump(ice, open(W + "brsig_ice_in_all.json", "w"))
json.dump(gl, open(W + "brsig_gl_in_all.json", "w"))
print("coverage: queries with 0 covered spectra:", sum(1 for m in ice if not m["spectra"]))
