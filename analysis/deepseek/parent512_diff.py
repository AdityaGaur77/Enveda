"""Unified diffs: kz VT cell / modules vs exp365 parent512 VT cell / modules."""
import difflib
from pathlib import Path

W = Path(r"analysis/deepseek/work/parent512")
PAIRS = [("vtcell.py", "VT cell"), ("vt_core.py", "vt_core.py"), ("vt_runner.py", "vt_runner.py"),
         ("vt_kit_features.py", "vt_kit_features.py"), ("vt_kit_model.py", "vt_kit_model.py")]

for fname, label in PAIRS:
    a = (W / f"kz_{fname}").read_text(encoding="utf-8").splitlines(keepends=True)
    b = (W / f"e365_{fname}").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = list(difflib.unified_diff(a, b, f"kz/{fname}", f"e365/{fname}", n=2))
    (W / f"diff_{fname}.txt").write_text("".join(diff), encoding="utf-8")
    adds = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    dels = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    print(f"{label}: kz {len(a)} lines -> e365 {len(b)} lines, +{adds} -{dels}, diff lines {len(diff)}")
