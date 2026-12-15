import re, sys, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_v66ag_cell5.py", encoding="utf-8").read()
for m in re.finditer(r"\['te'\]\s*=|scope\['te'\]", src):
    a = max(0, m.start() - 100)
    b = min(len(src), m.end() + 400)
    print("…", src[a:b].replace("\\n", " ⏎ ")[:500], "…")
    print("-" * 70)
# also check notebook cells directly for te construction
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for m in re.finditer(r"scope\['te'\]\s*=", s):
        a = max(0, m.start() - 150)
        b = min(len(s), m.end() + 500)
        print(f"NOTEBOOK cell {i}:")
        print(s[a:b])
        print("=" * 70)
