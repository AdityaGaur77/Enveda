import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work"
OUT.mkdir(parents=True, exist_ok=True)

def dump(nb, idxs, tag):
    d = json.loads(Path(nb).read_text(encoding="utf-8"))
    for i in idxs:
        src = "".join(d["cells"][i].get("source", []))
        p = OUT / f"{tag}_cell{i}.py"
        p.write_text(src, encoding="utf-8")
        print(p, len(src))

dump(ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb", [0, 2, 28, 29, 52, 53, 54], "a511")
dump(ROOT / "kaggle/p500/casmi26-p500.ipynb", [38], "p500")
