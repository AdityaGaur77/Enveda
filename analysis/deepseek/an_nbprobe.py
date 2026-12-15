import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for k in range(2):
    nb = ROOT / f"kaggle/v66-sim{k}/casmi26-v66-sim{k}.ipynb"
    if not nb.exists():
        print("missing", nb)
        continue
    doc = json.loads(nb.read_text(encoding="utf-8"))
    print(f"== {nb.name}: {len(doc['cells'])} cells")
    for i, c in enumerate(doc["cells"]):
        src = "".join(c.get("source", []))
        hits = [t for t in ("_NNET", "n035net", "rerank_net", "build_graph", "library_raw_edges", "fused_rank",
                            "final_rank", "rank_rows", "gl_fuse", "rerank_multi") if t in src]
        if c.get("cell_type") == "code" and hits:
            print(f"  cell {i}: {hits}  len {len(src)}")
print("== cells dir")
for k in range(2):
    d = ROOT / f"kaggle/v66-sim{k}/cells"
    print(k, [p.name for p in sorted(d.iterdir())][:20] if d.exists() else "none")
