import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_frozen_0465.ipynb", encoding="utf-8"))
src = "".join(nb["cells"][32]["source"])
i = src.find("def molecule_channels")
print(src[i:i+3200])
