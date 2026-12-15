import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{i}/sim_truth.csv") for i in range(6)])
print(st.src.value_counts(dropna=False))
print(st.cls1.value_counts(dropna=False))
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
print("spectra", sp.shape, sp.columns.tolist())
print("unique", sp.inchikey14.nunique() if "inchikey14" in sp else None)
sim = set(st.ik.astype(str))
if "inchikey14" in sp.columns:
    s = set(sp.inchikey14.astype(str))
    print("sim in spectra", len(sim & s), "of", len(sim))
    print("pop in spectra", len(set(pd.read_parquet(W/'big_depth_population.parquet').key) & s))
