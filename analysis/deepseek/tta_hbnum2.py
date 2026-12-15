import json
d = json.load(open(r'C:/Users/adity/Downloads/Enveda/work/hardbench/baseline_report.json'))['np']['scores']
for k, v in d.items():
    print(f'{k:18s} MRR {v["MRR"]:.4f} [{v["MRR_ci"][0]:.4f},{v["MRR_ci"][1]:.4f}]  top1 {v["top1"]:.4f}  top3 {v.get("top3", float("nan")):.4f}')
