import json
from pathlib import Path
p = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\series_graph.json")
d = json.loads(p.read_text())
for s in d["sets"]:
    print(s["label"], "molecules", s["molecules"], "with_edge", s["with_edge"],
          "edges", s["edges"], "max_deg", s["max_deg"])
print("bench edges", d["big_depth_edges"])
