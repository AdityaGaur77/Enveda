import pandas as pd
df = pd.read_csv(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/extprec_rows_base.csv")
df["mass_pass"] = df.mass_pass.fillna(False).astype(bool)
hit = df[df.hit_smi.notna() & (df.best_cos > 0)]
print("molecules with any hit:", len(hit))
g = hit.groupby("q_adduct").agg(n=("best_cos", "size"), mass_pass=("mass_pass", "sum"),
                                med_ppm=("mass_ppm", lambda s: s.abs().median()))
g["pp"] = (g.mass_pass / g.n).round(3)
print(g.sort_values("n", ascending=False).head(14).to_string())
print("\nmass-gate rejects:", int((~hit.mass_pass).sum()),
      "| of which fallback-adduct queries:", int(((~hit.mass_pass) & hit.fallback_adduct).sum()))
print("correct among mass-passed, fallback adduct:",
      int(hit[hit.mass_pass & hit.fallback_adduct].correct.sum()), "/", int((hit.mass_pass & hit.fallback_adduct).sum()))
print("cos>=0.80 hits rejected by the mass gate:",
      int(((~hit.mass_pass) & (hit.best_cos >= 0.80)).sum()))
print(hit[(~hit.mass_pass) & (hit.best_cos >= 0.80)][["q_adduct", "best_cos", "mass_ppm", "q_nm"]].head(12).to_string())
