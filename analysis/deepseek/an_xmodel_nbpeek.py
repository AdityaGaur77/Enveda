"""Peek the p514-kz deployment notebook's cell list to ground the drop-in cell."""
import json

nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\casmi26-p514-kz.analog.ipynb",
                    encoding="utf-8"))
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    lines = [l for l in src.splitlines() if l.strip()]
    head = next((l for l in lines if not l.strip().startswith("#")), "(comment-only)")
    tags = [w for w in ("DUMP_ROWS", "rank_rows", "ENG1_DUMP", "submission.csv", "ANALOG",
                        "fusion", "c29", "ICE", "GLACIER", "_hedge_swap", "analog_merge") if w in src]
    print(f"{i:2d} {c['cell_type']:8s} {len(src):7d} | {head[:90]} | {tags[:6]}")
