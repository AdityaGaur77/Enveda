import pandas as pd, numpy as np, json
R = r"C:/Users/adity/Downloads/Enveda"
P = pd.read_csv(f"{R}/analysis/deepseek/work/r5z_models.csv")
print(P.groupby(P.adducts.map(lambda a: "[M+NH4]+" if a.startswith("[M+NH4]+") else "[M-H]-" if a.startswith("[M-H]-") else "[M+H]+" if a.startswith("[M+H]+") else "other")).agg(
    n=("mid", "size"), cands=("n_cands", "median"), mass=("mass", "median"), libmax=("libmax", "median")).round(2).to_string())
for s in ["nn_ctrl", "nn_synth", "sb_sverse"]:
    print(s, "truth rank median by adduct:",
          P.groupby(P.adducts.map(lambda a: "[M+NH4]+" if a.startswith("[M+NH4]+") else "[M-H]-" if a.startswith("[M-H]-") else "[M+H]+" if a.startswith("[M+H]+") else "other"))[s + "_rank"].median().round(1).to_dict())
