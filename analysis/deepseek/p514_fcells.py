"""Print the decisive lines of every p514 notebook's fusion cell (the ICE+GL rerank call and its inputs)."""
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p514\work")
PAT = re.compile(r"rerank_multi\(|ice_candidates\(|\[0\.\d+, 0\.\d+\]|top_n=|min_covered=|_top25 = |_cands\[:|\[1:\]|ICEGL_GL_POLICY\s*=|R1_LOCK|_r1|budget|run_ice\(|run_gl\(")

for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    files = sorted(d.glob("c*.py"))
    best = None
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        if "rerank_multi(" in t and ("ice_candidates" in t or "_FW" in t):
            best = f
            break
    print("=" * 100)
    print(d.name, "->", best.name if best else "NO fusion cell")
    if not best:
        continue
    lines = [ln.strip() for ln in best.read_text(encoding="utf-8", errors="replace").splitlines()]
    hits = [ln for ln in lines if PAT.search(ln)]
    for ln in hits:
        print("  |", ln[:190])
