import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
s = "".join(nb["cells"][9]["source"])
print("cell9 len", len(s))
print(s[:1500])
open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_cell9_head.txt", "w", encoding="utf-8").write(s[:200000])
