import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import series_tier_bench as st

t0 = time.time()
st._init()
print("init", round(time.time() - t0, 1), flush=True)

pop = pd.read_parquet(st.WORK / "big_depth_population.parquet").head(1)
sp = pd.read_parquet(st.WORK / "big_depth_tims_spectra.parquet")
cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
        "ms2_mzs", "ms2_normalized_intensities"]
sp = sp[cols].copy()
sp["inchikey14"] = sp.inchikey14.astype(str)
by = {}
for r in sp.itertuples(index=False):
    by.setdefault(r.inchikey14, []).append(dict(
        mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=float(r.precursor_mz),
        adduct=r.adduct, ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
r = pop.iloc[0]
task = (str(r.key), str(r.key), float(r.mass), by[str(r.key)])
t1 = time.time()
out = st.job(task)
print("job", round(time.time() - t1, 1), "keys", out.get("n_keys"), "secs", out.get("secs"), flush=True)
print("scaffold cost test")
t2 = time.time()
for s in [x[2] for x in out["cand"][:200]]:
    st._scaffold(s)
print("200 scaffolds", round(time.time() - t2, 2), flush=True)
