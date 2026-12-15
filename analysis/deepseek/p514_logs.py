"""Extract the fusion status lines from the local fusion-era run logs."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda\work")
DIRS = ["out_v51-fuse80_v1", "out_v51-icenogl_v1", "out_v52-icelam2_v1", "out_v56-icelam05_v1",
        "out_v56-gleach_v1", "out_v46-gl2_v1", "out_v46-gl4_v1", "out_v57-ft2-all_v11",
        "out_v57-ft2-mh_v1", "out_v57-ft2-nomh_v1"]
PAT = re.compile(r"ICE\+GL|reranked=|icegl2|ICE\+GL finished|meta|budget|MRR|mrr|score", re.I)

for d in DIRS:
    p = ROOT / d
    if not p.is_dir():
        print(f"-- {d}: MISSING")
        continue
    logs = sorted(p.glob("*.log"))
    print("=" * 90)
    print(d, [l.name for l in logs])
    for lg in logs:
        txt = lg.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()
        hits = [ln for ln in lines if PAT.search(ln) and len(ln) < 4000]
        print(f"  {lg.name}: {len(lines)} lines, {len(hits)} hits")
        for ln in hits[:12]:
            print("   |", ln.strip()[:400])
