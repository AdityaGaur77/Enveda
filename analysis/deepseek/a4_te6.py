import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_frozen_0465.ipynb", encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for kw in ["test.parquet", "collision_energy", "merged", "spectrum cache", "query"]:
        if kw in src:
            print(f"--- cell {i} has {kw} (len {len(src)})")
            for m in re.finditer(re.escape(kw), src):
                a = max(0, m.start() - 130)
                b = min(len(src), m.end() + 200)
                print("   …", src[a:b].replace("\n", " ⏎ ")[:330], "…")
            break
