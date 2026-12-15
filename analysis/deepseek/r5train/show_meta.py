import json, glob, os
for p in sorted(glob.glob(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\meta_*\dataset-metadata.json")):
    d = json.load(open(p, encoding="utf-8"))
    print("=" * 20, d.get("title"), "|", d.get("id"))
    for k in ("subtitle", "description"):
        v = d.get(k)
        if v:
            print(f"[{k}]")
            print(v)
    print("keywords:", d.get("keywords"))
