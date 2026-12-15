import json, io, os

NB = r"kaggle/a511-nist/casmi26-a511-nist.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
out = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if "_apex_extlib_overlay" in src or "EXTLIB_TAU" in src:
        out.append((i, src))
print("cells with match:", [i for i, _ in out])
os.makedirs(r"analysis/deepseek", exist_ok=True)
for i, src in out:
    p = r"analysis/deepseek/_stage7_cell_%d.py" % i
    open(p, "w", encoding="utf-8").write(src)
    print(p, len(src.splitlines()), "lines")
