import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
ns = {"__name__": "cell_unit"}
src = (ROOT / "analysis/deepseek/analog_cell.py").read_text(encoding="utf-8")
exec(compile(src, "analog_cell.py", "exec"), ns)
merge = ns["_analog_merge"]

base = [f"b{i}" for i in range(25)]
new = [f"n{i}" for i in range(5)]
out = merge(base, new)
print("base", base[:6], "...")
print("out ", out[:12])
assert out[0] == "b0" and out[1] == "n0" and out[2] == "b1" and out[3] == "n1"
assert out[4] == "b2" and out[5] == "n2" and out[6] == "b3" and out[7] == "n3"
assert out[8] == "b4" and out[9] == "n4" and out[10] == "b5"
assert len(out) == 25
# duplicates collapsed, no duplicate survives
d = merge(["a", "b", "c"], ["x", "a", "y", "b", "z"])
print("dedupe", d)
assert len(d) == len(set(d)) and d[1] == "x"
# short base
s = merge(["a"], ["x", "y", "z", "w", "v"])
print("short", s)
assert s == ["a", "x", "y", "z", "w", "v"]
# full 5 positions with 25 base: last five base entries are pushed out
print("tail", out[-5:])
print("merge unit ok")
