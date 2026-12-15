import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb", encoding="utf-8"))
s = "".join(nb["cells"][32]["source"])
print("cell32 len", len(s))
print(s[:2200])
