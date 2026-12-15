"""Build the held-out timsTOF class-3 population for the PubChem depth test."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
c3 = pd.read_csv(ROOT / "analysis/deepseek/big_depth_alias_keys.csv", dtype=str)
c3["mass"] = pd.to_numeric(c3.mass)
c3["pc"] = c3.pc.astype(str).str.lower().eq("true")
tim = c3[c3.inst.astype(str).str.contains("tims", case=False) & c3.pc & c3.sanpier_key.notna()].copy()

sp = pd.read_parquet(
    ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
    columns=["key", "split"],
)
val = set(sp.loc[sp.split == "validation", "key"].astype(str))
tim = tim[tim.sanpier_key.isin(val)].copy()

pf = pq.ParquetFile(ROOT / "data/train.parquet")
print("train columns", pf.schema_arrow.names)
cols = [
    "inchikey14", "instrument_type", "adduct", "ionization_mode", "precursor_mz",
    "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
]
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=cols, filters=[("inchikey14", "in", tim.key.tolist())])
tr["inchikey14"] = tr.inchikey14.astype(str)
print("matched spectra rows", len(tr), "truths", tim.key.nunique())
print("instruments", tr.instrument_type.astype(str).str.lower().value_counts().head(10).to_dict())
trt = tr[tr.instrument_type.astype(str).str.contains("tims", case=False)].copy()
print("timsTOF rows", len(trt), "truths with timsTOF", trt.inchikey14.nunique())
counts = trt.groupby("inchikey14").size()
tim["n_tims_spectra"] = tim.key.map(counts).fillna(0).astype(int)
tim = tim[tim.n_tims_spectra > 0].copy()
print("population", len(tim), "spectra per truth", tim.n_tims_spectra.describe().to_dict())
print("adducts", trt.adduct.astype(str).value_counts().head(15).to_dict())
print("modes", trt.ionization_mode.astype(str).value_counts().to_dict())
print("mass quantiles", tim.mass.quantile([0, .25, .5, .75, 1]).to_dict())
tim[["key", "sanpier_key", "mass", "n_tims_spectra"]].to_parquet(
    ROOT / "analysis/deepseek/work/big_depth_population.parquet", index=False
)
trt.to_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet", index=False)
