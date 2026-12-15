import json, difflib, sys, hashlib
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
P = {
    "omer": ROOT / "ref_notebooks/1205/omerfarukmerey_casmi26-lb-0-524-rerank-only-where-it-helps/casmi26-lb-0-524-rerank-only-where-it-helps.ipynb",
    "xuch": ROOT / "ref_notebooks/1205/xuchentao_casmi26-0524-strat/casmi26-0524-strat.ipynb",
    "mize": ROOT / "ref_notebooks/1205/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb",
}
md = {}
for k, p in P.items():
    nb = json.loads(p.read_text(encoding="utf-8"))
    md[k] = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
print({k: [hashlib.sha1(x.encode()).hexdigest()[:8] for x in v] for k, v in md.items()})
a, b = md["omer"], md["xuch"]
print("counts", len(a), len(b))
for i in range(min(len(a), len(b))):
    if a[i] != b[i]:
        d = list(difflib.unified_diff(a[i].splitlines(), b[i].splitlines(), lineterm="", n=1))
        print(f"\n--- md[{i}] differs: {len(d)} lines")
        print("\n".join(d[:40]))
