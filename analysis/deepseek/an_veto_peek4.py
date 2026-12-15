import json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_mix_results.json").read_text())
print("shares", d["shares"])
print("gate entries", len(d["gate"]))
for g in d["gate"][:6]:
    print(g)
