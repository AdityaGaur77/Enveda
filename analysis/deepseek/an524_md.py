import json, sys, hashlib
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
out = []
for k, p in NBS.items():
    nb = json.loads(p.read_text(encoding="utf-8"))
    out.append(f"\n\n################ {k}  ({p.parent.name})")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "markdown":
            s = "".join(c.get("source", []))
            out.append(f"\n----- md[{i}] -----\n{s}")
Path(ROOT/"analysis/deepseek/_an524_md.txt").write_text("\n".join(out), encoding="utf-8")
print("ok", len("\n".join(out)))
