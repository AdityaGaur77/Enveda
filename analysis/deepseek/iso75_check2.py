import pandas as pd
from pathlib import Path
W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")
x = pd.read_csv(W / "iso75_final.csv")
print("d_pop>0", int((x.d_pop > 0).sum()), "==0", int((x.d_pop == 0).sum()),
      "both present", int(x.d_pop.notna().sum()))
print("scaff_equal", int(x.scaff_equal.sum()))
print("T1+T2", int(x.audit_type.isin(["T1", "T2"]).sum()))
print("T1+T2+T3+T4", int(x.audit_type.isin(["T1", "T2", "T3", "T4"]).sum()))
