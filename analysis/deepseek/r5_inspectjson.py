import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
A = json.load(open(W + "r5_analysis_300_deep300.json"))
print(list(A.keys()))
for k, v in A.items():
    if isinstance(v, dict):
        print(k, "->", list(v.keys())[:20])
    elif isinstance(v, list):
        print(k, "list len", len(v), v[:3] if len(str(v[:3])) < 200 else "")
    else:
        print(k, "=", v)
