"""AN_XADD local-only schema and source checks; writes no data outside analysis/deepseek."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
DS = ROOT / "analysis/deepseek"
WORK = DS / "work"
NB = DS / "casmi26-p514-kz.analog.ipynb"


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    last = "".join(nb["cells"][-1].get("source", []))
    analog = (DS / "analog_cell.py").read_text(encoding="utf-8")
    print("last cell", len(nb["cells"]) - 1, "chars", len(last),
          "equals analog_cell.py", last == analog,
          "sha256", hashlib.sha256(last.encode()).hexdigest())
    nnet_cells = [i for i, c in enumerate(nb["cells"]) if "def library_raw_edges" in "".join(c.get("source", []))]
    print("nnet cells", nnet_cells)
    if nnet_cells:
        src = "".join(nb["cells"][nnet_cells[-1]]["source"])
        out = WORK / "an_xadd_nnet_cell.py"
        out.write_text(src, encoding="utf-8")
        disk = WORK / "nnet_cell.py"
        print("nnet equals work/nnet_cell.py", disk.exists() and disk.read_text(encoding="utf-8") == src,
              "chars", len(src))

    src = pq.ParquetFile(ROOT / "data/train.parquet")
    print("train rows", src.metadata.num_rows, "columns", src.schema.names)
    light = pq.read_table(ROOT / "data/train.parquet", columns=["adduct", "ionization_mode", "inchikey14"],
                          use_threads=False).to_pandas()
    print("train adduct counts", light.adduct.value_counts(dropna=False).to_dict())
    print("train polarity x adduct")
    print(light.groupby(["ionization_mode", "adduct"], dropna=False).size().to_string())
    native = set(light.loc[light.adduct.isin(["[M+H]+", "[M-H]-"]), "inchikey14"].dropna().astype(str))
    other = light[~light.adduct.isin(["[M+H]+", "[M-H]-"])]
    other_keys = set(other.inchikey14.dropna().astype(str))
    print("native keys", len(native), "other-form keys", len(other_keys),
          "other-form-only keys", len(other_keys - native))
    for ad, g in other.groupby("adduct"):
        keys = set(g.inchikey14.dropna().astype(str))
        print("other-only", ad, len(keys - native), "/", len(keys))

    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    print("bench rows", len(sp), "molecules", sp.inchikey14.nunique(),
          "adducts", sp.adduct.value_counts().to_dict(),
          "modes", sp.ionization_mode.value_counts().to_dict())
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    print("population", len(pop), "columns", pop.columns.tolist())
    for name in ["analog_var_neighbors_2ad.parquet", "analog_deployed_neighbors.parquet",
                 "an_cold_enveda_neighbors.parquet", "an_cold2_neighbors.parquet"]:
        p = WORK / name
        if p.exists():
            d = pd.read_parquet(p)
            print(name, len(d), d.key.nunique(), d.columns.tolist())


if __name__ == "__main__":
    main()
