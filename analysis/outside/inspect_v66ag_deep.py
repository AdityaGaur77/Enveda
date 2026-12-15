import json, re, base64, lzma, os, glob

# 1. Inspect p524 cell 7 MODULES safely
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
s7 = "".join(nb["cells"][7]["source"])
c7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s7).group(1))).decode("utf-8", errors="replace")
for mod in ["neural_scores.py", "consensus.py", "outsiders.py", "ranking.py"]:
    m = re.search(rf"MODULES\['{re.escape(mod)}'\] = (.*)\n", c7)
    if m:
        txt = eval(m.group(1))
        print(f"=== MODULES[{mod}] ({len(txt)}c) ===")
        print(txt[:2500])

# 2. Decode key V66AG cells: 16 (D-L1), 18 (ExtLib2), 19 (P5 Tail), 20 (FR 3-25), 22 (UNIQ), 24 (NPF)
for ci in [16, 18, 19, 20, 22, 24]:
    sc = "".join(nb["cells"][ci]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", sc)
    if m:
        dec = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")
        print(f"\n=== CELL {ci} ({len(dec)}c) head ===")
        print("\n".join(dec.splitlines()[:45]))

# 3. List files inside key ext/ directories
for d in ["ext/ahmedberatozer__casmi26-v4b-models", "ext/ahmedberatozer__casmi26-v3-models",
          "ext/prvsiyan__casmi26-fp-models-v2", "ext/prvsiyan__casmi26-ranker-features",
          "ext/hjyact_ice", "ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark",
          "ext/dmitriigluzdov__casmi26-open-model-and-candidate-resources"]:
    if os.path.exists(d):
        print(f"\n=== {d} ===")
        for root, _, files in os.walk(d):
            for f in files[:20]:
                print(" ", os.path.relpath(os.path.join(root, f), d))
