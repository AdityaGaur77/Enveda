import json
import py_compile
import tempfile
from pathlib import Path

p = Path(r"analysis/deepseek/casmi26-p514-kz.analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("bytes", p.stat().st_size, "cells", len(nb["cells"]), "kernelspec", nb["metadata"].get("kernelspec", {}).get("name"))
src = "".join(nb["cells"][-1]["source"])
print("last cell", nb["cells"][-1]["cell_type"], "chars", len(src), "lines", src.count("\n"))
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
    fh.write(src)
    tmp = Path(fh.name)
py_compile.compile(str(tmp), doraise=True)
tmp.unlink()
print("compiles ok; starts:", src.splitlines()[0])
print("has PIPELINE_DONE gate:", "PIPELINE_DONE" in src)
