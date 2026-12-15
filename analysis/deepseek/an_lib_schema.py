import pandas as pd
import pyarrow.parquet as pq

R = r"C:/Users/adity/Downloads/Enveda"
for p, cols in [
    (f"{R}/data/train.parquet", None),
    (f"{R}/ext/extlibA/ext_meta.parquet", None),
    (f"{R}/ext/massbank/spectra.parquet", None),
    (f"{R}/ext/massbank/structures_with_fingerprints.parquet", None),
    (f"{R}/analysis/deepseek/work/big_depth_population.parquet", None),
    (f"{R}/analysis/deepseek/work/big_depth_tims_spectra.parquet", None),
]:
    try:
        s = pq.read_schema(p)
        print("===", p.split("Enveda/")[-1], "rows?", "")
        for f in s:
            print("   ", f.name, f.type)
    except Exception as e:
        print("ERR", p, e)
