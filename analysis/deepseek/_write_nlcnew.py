"""Write the exact NLC patch 'new' string to analysis/deepseek/nlc_patch_new.txt (and verify it matches
out_class3/nlc_patch.json)."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nlc = (ROOT / "analysis/deepseek/p514/work/casmi26-exp365-parent512-icegl065-r1lock/c30.py").read_text(encoding="utf-8")
old = "# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====\n"
new = nlc.rstrip("\n") + "\n\n\n" + old
(ROOT / "analysis/deepseek/nlc_patch_new.txt").write_text(new, encoding="utf-8", newline="\n")
ref = json.loads((ROOT / "analysis/deepseek/out_class3/nlc_patch.json").read_text(encoding="utf-8"))
print("new matches out_class3/nlc_patch.json:", new == ref["new"], "| chars:", len(new))
print("old matches:", old == ref["old"])
