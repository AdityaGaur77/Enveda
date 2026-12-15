import json
from pathlib import Path

NB = Path(r"C:\Users\adity\Downloads\Enveda\ref_notebooks\p514")
for d in sorted(p for p in NB.iterdir() if p.is_dir()):
    nb = json.loads((d / f"{d.name}.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
    md = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
    # the fusion cell = the one with rerank_multi + ice_candidates
    fuse = [i for i, s in enumerate(code) if "rerank_multi(" in s and "ice_candidates" in s]
    print(f"{d.name:52s} code={len(code):3d} md={len(md):3d} chars={sum(len(s) for s in code):7d} "
          f"fuse_code_cell={fuse}")
