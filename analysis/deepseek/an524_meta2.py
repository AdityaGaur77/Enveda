import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
base = None
for p in sorted((ROOT/"ref_notebooks/1205").glob("*/kernel-metadata.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    ds = tuple(sorted(d.get("dataset_sources", [])))
    ks = tuple(sorted(d.get("kernel_sources", [])))
    cs = tuple(sorted(d.get("competition_sources", [])))
    print(p.parent.name, len(ds), "datasets", len(ks), "kernels", len(cs), "comps")
    if base is None:
        base = (ds, ks, cs)
    else:
        print("   same datasets:", ds == base[0], "same kernels:", ks == base[1])
        if ds != base[0]:
            print("   only here:", set(ds) - set(base[0]), "missing:", set(base[0]) - set(ds))
