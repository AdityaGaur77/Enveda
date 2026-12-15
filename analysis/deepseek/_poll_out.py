import json
import os

d = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3"
for f in sorted(os.listdir(d)):
    fp = os.path.join(d, f)
    print(f"{os.path.getsize(fp):>10} {f}")

p = os.path.join(d, "panel_hidden_population.csv")
if os.path.exists(p):
    import pandas as pd
    pop = pd.read_csv(p)
    print("\npanel dbdrop-hidden:", len(pop))
    print("in-window:", int(pop.in_window.sum()), "| npar>0:", int((pop.npar_vt > 0).sum()),
          "| in-window & npar>0:", int((pop.in_window & (pop.npar_vt > 0)).sum()))
    print(pop.head(10).to_string())
