"""Align cells across the six notebooks and dump exact per-cell diffs.

Output: analysis/deepseek/_an524_cells.json  (normalized sources + hashes)
        analysis/deepseek/_an524_diffs.txt   (readable per-pair diffs)
"""
import json, hashlib, sys, difflib
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
OUT = ROOT / "analysis/deepseek"

NBS = {
    "p521": ROOT / "kaggle/p521/casmi26-p521.ipynb",
    "omer": ROOT / "ref_notebooks/1205/omerfarukmerey_casmi26-lb-0-524-rerank-only-where-it-helps/casmi26-lb-0-524-rerank-only-where-it-helps.ipynb",
    "xuch": ROOT / "ref_notebooks/1205/xuchentao_casmi26-0524-strat/casmi26-0524-strat.ipynb",
    "kozy": ROOT / "ref_notebooks/1205/kozykappa_casmi26-beyond-0-524-late-stage-rerank-tuning/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb",
    "mize": ROOT / "ref_notebooks/1205/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb",
    "roma": ROOT / "ref_notebooks/1205/romantamrazov_casmi-2026-spectral-parallax/casmi-2026-spectral-parallax.ipynb",
}


def src(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def norm(s):
    # normalise trailing whitespace and CRLF so cosmetic edits do not create diffs
    return "\n".join(ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n")).strip("\n")


data = {}
for k, p in NBS.items():
    nb = json.loads(p.read_text(encoding="utf-8"))
    cells = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = norm(src(c))
        cells.append({"i": i, "h": hashlib.sha1(s.encode()).hexdigest()[:12], "n": len(s.split("\n")), "src": s})
    data[k] = cells

BASE = "p521"
base_hashes = {c["h"]: c["i"] for c in data[BASE]}

out = []
for k in NBS:
    cells = data[k]
    out.append(f"\n===== {k}: {len(cells)} code cells, bytes={sum(len(c['src']) for c in cells)}")
    for c in cells:
        flag = "=" if c["h"] in base_hashes else "+"
        out.append(f"  [{c['i']:3d}] {flag} {c['h']} lines={c['n']:5d} | {c['src'].splitlines()[0][:80]}")

# how many distinct hashes per notebook and shared across all
allh = {k: [c["h"] for c in data[k]] for k in NBS}
common = set(allh[BASE])
for k in NBS:
    common &= set(allh[k])
out.append(f"\n--- hashes common to all six: {len(common)}")
for h in common:
    idx = {k: next(c["i"] for c in data[k] if c["h"] == h) for k in NBS}
    out.append(f"  {h} " + " ".join(f"{k}:{i}" for k, i in idx.items()))

(OUT / "_an524_diffs.txt").write_text("\n".join(out), encoding="utf-8")
(OUT / "_an524_cells.json").write_text(json.dumps(data), encoding="utf-8")
print("\n".join(out[:40]))
print("...")
print(f"wrote {OUT/'_an524_diffs.txt'} and _an524_cells.json")
