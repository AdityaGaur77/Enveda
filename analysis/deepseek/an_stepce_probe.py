"""Probe bench_npc.json structure: CE fields per spectrum, row-dump alignment, glacier file shape."""
import json, pickle, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"; D = f"{ROOT}/work/r1bench"

bench = json.load(open(f"{D}/bench_npc.json"))
print("n molecules:", len(bench))
m = bench[0]
print("mol keys:", sorted(m.keys()))
print("spectra[0] keys:", sorted(m["spectra"][0].keys()))
print("spectra[0] sample (no peaks):", {k: v for k, v in m["spectra"][0].items() if k not in ("mz", "it")})
print("cands[0] keys:", sorted(m["cands"][0].keys()))
print("cands[0] sample:", {k: v for k, v in m["cands"][0].items() if k != "smiles"})

# CE representation over all spectra
import collections
ce_kinds = collections.Counter()
stepped = 0
mols_stepped = 0
mols_both = 0
for m in bench:
    has_step = has_single = False
    for s in m["spectra"]:
        ce = s.get("ce_ev", s.get("ce"))
        if isinstance(ce, (list, tuple)):
            ce_kinds["list_len%d" % len(ce)] += 1
            if len(ce) > 1:
                stepped += 1; has_step = True
            else:
                has_single = True
        elif ce is None:
            ce_kinds["none"] += 1
        else:
            ce_kinds["scalar:%s" % type(ce).__name__] += 1
            has_single = True
    mols_stepped += has_step
    mols_both += (has_step and has_single)
print("ce kinds:", dict(ce_kinds))
print("stepped spectra:", stepped, "| molecules with stepped:", mols_stepped, "| both stepped+single:", mols_both)

# check alternate CE-ish fields on a stepped spectrum if any
for m in bench:
    for s in m["spectra"]:
        ce = s.get("ce_ev", s.get("ce"))
        if isinstance(ce, (list, tuple)) and len(ce) > 1:
            print("stepped spectrum fields:", sorted(s.keys()))
            print({k: v for k, v in s.items() if k not in ("mz", "it")})
            break
    else:
        continue
    break

# dump_npc rows vs spectra alignment
d = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl", "rb"))
print("\ndump keys:", list(d.keys()), "| mols:", len(d["mols"]), "T=%.4g fpw=%s" % (d["temperature"], d["fpw"]))
dm = d["mols"][m["mid"]] if m["mid"] in d["mols"] else d["mols"][next(iter(d["mols"]))]
mid0 = next(k for k in d["mols"] if k == m["mid"]) if m["mid"] in d["mols"] else next(iter(d["mols"]))
dm = d["mols"][mid0]
bm = next(x for x in bench if x["mid"] == mid0)
print("sample mol", mid0, "rows:", len(dm["rows"]), "spectra:", len(bm["spectra"]), "cos_raw shape:", dm["cos_raw"].shape)
# exact (prec, adduct) ordered alignment check
j = 0
ok = True
for r in dm["rows"]:
    found = False
    while j < len(bm["spectra"]):
        s = bm["spectra"][j]; j += 1
        if float(s["prec"]) == r["prec"] and s.get("adduct") == r["adduct"]:
            found = True; break
    if not found:
        ok = False; print("  alignment failed at row", r); break
print("ordered (prec,adduct) alignment exact:", ok)

# glacier file shape
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))
k0 = next(iter(gl))
print("\nglacier n mols:", len(gl), "| entry type:", type(gl[k0]).__name__, "| sample:", dict(list(gl[k0].items())[:2]) if isinstance(gl[k0], dict) else gl[k0])
