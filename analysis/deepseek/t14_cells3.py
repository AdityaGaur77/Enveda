"""t14_cells3.py - locate the TNP swap in tnc/tnw cell 37 vs wca/r2w; show metadata dataset_sources."""
import json, os, difflib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load(slug):
    d = os.path.join(ROOT, "kaggle", slug)
    nb_file = [f for f in os.listdir(d) if f.endswith(".ipynb")][0]
    nb = json.load(open(os.path.join(d, nb_file), encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md = json.load(open(os.path.join(d, "kernel-metadata.json"), encoding="utf-8"))
    return cells, md

for a, b in [("p531wca", "p531tnc"), ("p531r2w", "p531tnw")]:
    ca, ma = load(a); cb, mb = load(b)
    print(f"--- {b} vs {a}: dataset_sources delta:")
    sa, sb = set(ma.get("dataset_sources", [])), set(mb.get("dataset_sources", []))
    print("   only", b, ":", sorted(sb - sa))
    print("   only", a, ":", sorted(sa - sb))
    diffs = []
    for i, (x, y) in enumerate(zip(ca, cb)):
        sx = "".join(x["source"]) if isinstance(x["source"], list) else x["source"]
        sy = "".join(y["source"]) if isinstance(y["source"], list) else y["source"]
        if sx != sy:
            diffs.append((i, sx, sy))
    print(f"   cells differing: {[i for i, _, _ in diffs]}")
    for i, sx, sy in diffs[:2]:
        dl = [l for l in difflib.unified_diff(sx.splitlines(), sy.splitlines(), lineterm="", n=1)
              if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))][:14]
        print(f"   cell {i} diff:")
        for l in dl:
            print("     ", l[:200])
