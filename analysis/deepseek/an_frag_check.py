"""One-off: confirm the deployed operating point index in the frozen bench output."""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_frag_warm2.json").read_text())
print("model_lams", d.get("model_lams"))
m = d["mrr5_merge"]
for i in range(1, 6):
    print(i, m.get(f"rank_m{i}_amean"))
print("m5 amean", m.get("rank_m5_amean"), "m4 amean", m.get("rank_m4_amean"))
print("keys sample", [k for k in m if k.startswith("rank_m5_")][:8])
