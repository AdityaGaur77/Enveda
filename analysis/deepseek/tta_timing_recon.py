"""Extract persisted run timings from related local notebooks, without executing them."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = [
    ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb",
    ROOT / "ref_notebooks/casmi26-lb-0-509-47-7m-virtual-natural-products/casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb",
    ROOT / "ref_notebooks/0-509-casmi26-dual-neural-physical-isomer/0-509-casmi26-dual-neural-physical-isomer.ipynb",
    ROOT / "ref_notebooks/top511/koushikrudra_lb-0-51-casmi2-kmax-1/lb-0-51-casmi2-kmax-1.ipynb",
    ROOT / "ref_notebooks/new511_alexchilton_casmi26-0-511-what-moved-the-board-77-arms/casmi26-0-511-what-moved-the-board-77-arms.ipynb",
]
PATTERN = re.compile(r"done in|Pipeline time|elapsed|session |overlay budget|VT OVERLAY|logits for|virtual tier|neural rerank|NEURAL FEATURES|SUBMISSION READY|stage", re.I)
for path in NOTEBOOKS:
    print(f"\n=== {path.relative_to(ROOT)} ===")
    if not path.is_file():
        print("missing")
        continue
    notebook = json.loads(path.read_text(encoding="utf-8"))
    papermill = notebook.get("metadata", {}).get("papermill", {})
    if papermill:
        print("papermill", {k: papermill.get(k) for k in ("duration", "start_time", "end_time")})
    hits = 0
    for index, cell in enumerate(notebook.get("cells", [])):
        for output in cell.get("outputs", []):
            texts = []
            if "text" in output:
                texts.append(output["text"])
            if "text/plain" in output.get("data", {}):
                texts.append(output["data"]["text/plain"])
            for value in texts:
                text = "".join(value) if isinstance(value, list) else str(value)
                for line in text.splitlines():
                    if PATTERN.search(line):
                        print(f"cell {index}: {line[:700]}")
                        hits += 1
                        if hits >= 150:
                            break
                if hits >= 150:
                    break
            if hits >= 150:
                break
        if hits >= 150:
            break
    if not hits:
        print("no stored matching output lines")
