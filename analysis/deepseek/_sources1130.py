"""List the attached Kaggle data sources of our notebook and the ref notebooks."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sources(path):
    nb = json.load(open(path, encoding="utf-8"))
    md = nb.get("metadata", {})
    out = []
    kag = md.get("kaggle", {}) or {}
    for key in ("datasetDataSources", "kernelDataSources", "modelDataSources",
                "datasetSources", "kernelSources", "modelSources", "datasets"):
        val = kag.get(key) or md.get(key)
        if isinstance(val, list):
            for v in val:
                if isinstance(v, dict):
                    ref = v.get("reference") or v.get("datasetReference") or v
                    if isinstance(ref, dict):
                        out.append(str(ref.get("datasourceSlug") or ref.get("datasetSlug")
                                       or ref.get("slug") or ref.get("ref") or ref))
                    else:
                        out.append(str(ref))
                else:
                    out.append(str(v))
    return sorted(set(out))


paths = {"ours(a511-nist)": os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")}
for tag in ("hbnothave", "jtheyogi", "listenj", "mohit", "mraz1006", "rishabh"):
    hits = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))
    if hits:
        paths[tag] = hits[0]

for tag, p in paths.items():
    print("=" * 70)
    print(tag)
    for s in sources(p):
        print("   ", s)
