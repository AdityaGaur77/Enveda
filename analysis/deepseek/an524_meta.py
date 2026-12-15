import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
for p in sorted((ROOT/"ref_notebooks/1205").glob("*/kernel-metadata.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    print("\n##", p.parent.name)
    for k in ("title", "id", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_internet", "dataset_sources", "competition_sources", "kernel_sources"):
        if k in d:
            v = d[k]
            print(f"  {k}: {v if not isinstance(v, list) else (len(v), v[:3])}")
