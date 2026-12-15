"""Shape reconnaissance of the five 1205 notebooks vs kaggle/p521."""
import json, hashlib, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
NBS = {
    "p521": ROOT / "kaggle/p521/casmi26-p521.ipynb",
    "omer": ROOT / "ref_notebooks/1205/omerfarukmerey_casmi26-lb-0-524-rerank-only-where-it-helps/casmi26-lb-0-524-rerank-only-where-it-helps.ipynb",
    "xuch": ROOT / "ref_notebooks/1205/xuchentao_casmi26-0524-strat/casmi26-0524-strat.ipynb",
    "kozy": ROOT / "ref_notebooks/1205/kozykappa_casmi26-beyond-0-524-late-stage-rerank-tuning/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb",
    "mize": ROOT / "ref_notebooks/1205/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb",
    "roma": ROOT / "ref_notebooks/1205/romantamrazov_casmi-2026-spectral-parallax/casmi-2026-spectral-parallax.ipynb",
}


def load(p):
    nb = json.loads(p.read_text(encoding="utf-8"))
    return nb


def src(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def firstsig(s, n=90):
    for ln in s.splitlines():
        ln = ln.strip()
        if ln:
            return ln[:n]
    return "<blank>"


for name, p in NBS.items():
    nb = load(p)
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    md = [c for c in cells if c["cell_type"] != "code"]
    print(f"=== {name}: {p.name} size={p.stat().st_size} cells={len(cells)} code={len(code)} md={len(md)}")
    print("   nbformat", nb.get("nbformat"), nb.get("nbformat_minor"))
    for i, c in enumerate(cells):
        s = src(c)
        print(f"   [{i:3d}] {c['cell_type'][:2]} len={len(s):6d} {firstsig(s)}")
    print()
