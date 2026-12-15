"""Decode (never execute) LZMA+base64 source literals in selected p531r2w cells."""
import ast
import base64
import hashlib
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "analysis/deepseek/work/t12_slots_cells"
OUT = ROOT / "analysis/deepseek/work/t12_slots_decoded"
OUT.mkdir(parents=True, exist_ok=True)
for path in sorted(SRC.glob("cell_*.py")):
    cell = int(path.stem.split("_")[1])
    src = path.read_text(encoding="utf8")
    tree = ast.parse(src)
    seen = set()
    for j, node in enumerate(ast.walk(tree)):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or len(node.value) < 100:
            continue
        raw = None
        for decode in (base64.b85decode, base64.b64decode):
            try:
                raw = lzma.decompress(decode(node.value))
                break
            except Exception:
                pass
        if raw is None:
            continue
        h = hashlib.sha256(raw).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        p = OUT / f"cell_{cell:02d}_blob_{len(seen):02d}.txt"
        p.write_bytes(raw)
        preview = raw[:160].decode("utf8", errors="replace").replace("\n", "\\n")
        print(cell, j, len(raw), h[:16], p.name, preview)
    print("cell", cell, "decoded", len(seen))
