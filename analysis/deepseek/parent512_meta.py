import json
from pathlib import Path

for p in (Path(r"kaggle/p514-kz/kernel-metadata.json"),
          Path(r"ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/kernel-metadata.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    srcs = d.get("kernel_sources") or d.get("datasets") or []
    print("=====", p)
    print("datasets:", len(d.get("datasets") or []))
    for x in (d.get("datasets") or []):
        print("  ", x.get("dataset_sources") if isinstance(x, dict) else x)
    print("kernel_sources:", d.get("kernel_sources"))
    print("competition:", d.get("competition_sources"))
    print("enable_gpu:", d.get("enable_gpu"), "internet:", d.get("enable_internet"))
