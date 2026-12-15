import pandas as pd, numpy as np, pyarrow.parquet as pq, collections
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
df = pd.read_parquet(ROOT + r"\test.parquet")

print("== A. ionization_mode counts (rows) ==")
print(df.ionization_mode.value_counts().to_string())

print("\n== B. molecules by mode-set ==")
ms = df.groupby("molecule_id").ionization_mode.apply(lambda s: tuple(sorted(set(s))))
print(ms.value_counts().to_string())

print("\n== C. molecules by adduct-set ==")
as_ = df.groupby("molecule_id").adduct.apply(lambda s: tuple(sorted(set(s))))
print(as_.value_counts().to_string())

print("\n== D. collision_energy_orig_units ==")
print(df.collision_energy_orig_units.value_counts().to_string())

print("\n== E. negative-CE rows: orig vs ev list ==")
neg = df[df.collision_energy_orig.astype(str).str.startswith("-")]
print("rows with '-' CE orig:", len(neg))
for _, r in neg.head(8).iterrows():
    print(" ", r.molecule_id, r.adduct, r.ionization_mode, repr(r.collision_energy_orig), r.collision_energy_ev)

print("\n== F. base_peak_intensity vs n_peaks vs merged ==")
df["n_peaks"] = df.ms2_mzs.apply(len)
df["n_ce"] = df.collision_energy_ev.apply(len)
print(df.groupby("n_ce")[["base_peak_intensity", "n_peaks"]].describe().loc[:, (slice(None), ["mean", "50%"])].to_string())

print("\n== G. per-molecule: does BPI vary a lot across its spectra? ==")
g = df.groupby("molecule_id").base_peak_intensity
ratio = g.max() / g.min()
print("max/min BPI within molecule: median %.1f, p90 %.1f, max %.1f" % (ratio.median(), ratio.quantile(0.9), ratio.max()))
print("molecules with >10x BPI spread:", int((ratio > 10).sum()), "/", len(ratio))

print("\n== H. train.parquet schema ==")
sch = pq.read_schema(ROOT + r"\train.parquet")
print(sch.names)
