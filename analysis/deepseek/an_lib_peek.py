import json, os, glob

P = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
for f in sorted(glob.glob(os.path.join(P, "stats_*.json"))):
    print("==", os.path.basename(f))
    print(json.dumps(json.load(open(f)), indent=1)[:1500])
print()
for f in sorted(glob.glob(os.path.join(P, "score_*.json"))):
    print("==", os.path.basename(f))
    d = json.load(open(f))
    print(json.dumps(d, indent=1)[:2000])
