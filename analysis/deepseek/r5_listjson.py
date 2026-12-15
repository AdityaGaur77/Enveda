import json, glob, os
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in sorted(glob.glob(W + "r5_analysis_*.json")) + sorted(glob.glob(W + "r5_pricing*.json")):
    print(os.path.basename(f))
