"""t14_cells2.py - TNP marker check (exact) + p531s sel line + neon/px cell tails."""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print("ROOT =", ROOT)
for slug in ["p531s", "p531r2w", "p531wcap", "p531wca", "p531tnc", "p531tnw"]:
    d = os.path.join(ROOT, "kaggle", slug)
    if not os.path.isdir(d):
        print(slug, "NO DIR"); continue
    nb_file = [f for f in os.listdir(d) if f.endswith(".ipynb")][0]
    nb = json.load(open(os.path.join(d, nb_file), encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    joined = "\n<<<CELL>>>\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells)
    n_tnp = len(re.findall(r"v11tnp", joined))
    # p531s: show any 'sel =' line
    sels = [ln.strip() for ln in joined.splitlines() if ln.strip().startswith("sel =")]
    print(f"{slug}: v11tnp_markers={n_tnp} sels={len(sels)}")
    for s in sels[:2]:
        print("   ", s[:220])
