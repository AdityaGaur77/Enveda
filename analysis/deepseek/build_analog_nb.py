"""Build analysis/deepseek/casmi26-p514-kz.analog.ipynb = shipped notebook + the ANALOG cell.

Checks: JSON parses, the cell compiles, notebook size stays under the 1,048,576-byte limit,
and the only change is the appended cell (original cells byte-identical).
"""
import hashlib
import json
import py_compile
import tempfile
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SRC = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
CELL = ROOT / "analysis/deepseek/analog_cell.py"
OUT = ROOT / "analysis/deepseek/casmi26-p514-kz.analog.ipynb"
LIMIT = 1_048_576

code = CELL.read_text(encoding="utf-8")
assert "_ANALOG_NOTEBOOK" in code and "def _analog_overlay" in code

# compile check: the cell must be valid Python
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
    fh.write(code)
    tmp = Path(fh.name)
py_compile.compile(str(tmp), doraise=True)
tmp.unlink()
print("cell compiles")

raw = SRC.read_text(encoding="utf-8")
nb = json.loads(raw)
n_before = len(nb["cells"])
before = [json.dumps(c, sort_keys=True) for c in nb["cells"]]

nb["cells"].append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": code.splitlines(keepends=True),
})

after = [json.dumps(c, sort_keys=True) for c in nb["cells"]]
assert after[:n_before] == before, "original cells changed"
assert len(nb["cells"]) == n_before + 1

text = json.dumps(nb, ensure_ascii=False, indent=1)
out = OUT
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text, encoding="utf-8")
size = out.stat().st_size
print("cells", n_before, "->", len(nb["cells"]))
print("bytes", size, "limit", LIMIT, "headroom", LIMIT - size)
assert size < LIMIT, "notebook over the size limit"

back = json.loads(out.read_text(encoding="utf-8"))
assert back["cells"][-1]["source"] == code.splitlines(keepends=True)
print("round trip ok; last cell bytes", len("".join(back["cells"][-1]["source"])))
print("sha256 original", hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
      "patched", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
