import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
cells = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_an524_cells.json", encoding="utf-8"))
for k, v in cells.items():
    print(k, type(v).__name__, len(v) if hasattr(v, "__len__") else "")
