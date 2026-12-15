import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
g = json.loads((W / "series_graph.json").read_text())
edges = g["big_depth_edges"]
nodes = sorted({a for a, b, w in edges} | {b for a, b, w in edges})
print("edges", len(edges), "nodes", len(nodes))
print("degree", {n: sum(1 for a, b, w in edges if n in (a, b)) for n in nodes})
print(json.dumps({k: v for k, v in g.items() if not isinstance(v, list)}, indent=1))
