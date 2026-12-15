"""Count non-example dehydration queries that are held out of sanpier training."""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
WATER = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"]
cols = ["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "instrument_type",
        "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
t = pq.read_table(R / "data/train.parquet", columns=cols,
                  filters=[("adduct", "in", WATER)]).to_pandas()
man = pd.read_parquet(R / "ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet",
                      columns=["key", "split"])
sm = dict(zip(man.key.astype(str), man.split.astype(str)))
t["split"] = t.inchikey14.astype(str).map(sm).fillna("missing")
t["tof"] = t.instrument_type.astype(str).str.lower().str.contains("tof") | \
           t.instrument_type.astype(str).str.lower().str.contains("qft") | \
           t.instrument_type.astype(str).str.lower().str.contains("itft")
print("rows", len(t), "molecules", t.inchikey14.nunique())
print("libraries", t.groupby("ingest_lib").inchikey14.nunique().sort_values(ascending=False).to_dict())
print("splits rows", t.split.value_counts().to_dict())
print("splits molecules", t.groupby("split").inchikey14.nunique().to_dict())
for name, d in [
    ("nonexample_heldout", t[(t.ingest_lib != "enveda-np-examples") & t.split.isin(["validation", "test"])]),
    ("nonexample_heldout_tof", t[(t.ingest_lib != "enveda-np-examples") & t.split.isin(["validation", "test"]) & t.tof]),
    ("np_examples", t[t.ingest_lib == "enveda-np-examples"]),
]:
    print("\n", name, "rows", len(d), "molecules", d.inchikey14.nunique())
    print("  adduct rows", d.adduct.value_counts().to_dict())
    print("  adduct molecules", d.groupby("adduct").inchikey14.nunique().to_dict())
    print("  libraries", d.groupby("ingest_lib").inchikey14.nunique().sort_values(ascending=False).to_dict())
    print("  instruments", d.groupby("instrument_type").inchikey14.nunique().sort_values(ascending=False).head(15).to_dict())

out = dict(rows=len(t), molecules=int(t.inchikey14.nunique()),
           split_molecules=t.groupby("split").inchikey14.nunique().to_dict(),
           heldout_nonexample=int(t[(t.ingest_lib != "enveda-np-examples") & t.split.isin(["validation", "test"])].inchikey14.nunique()),
           heldout_nonexample_tof=int(t[(t.ingest_lib != "enveda-np-examples") & t.split.isin(["validation", "test"]) & t.tof].inchikey14.nunique()))
json.dump(out, open(W / "br_top_h2o_split_probe.json", "w"), indent=1)
