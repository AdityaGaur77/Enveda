import numpy as np, pandas as pd

def show(name, path, n=3):
    try:
        d = pd.read_parquet(path)
        print("==", name, d.shape)
        print(d.columns.tolist())
        print(d.head(n).to_string()[:2000])
        return d
    except Exception as e:
        print("==", name, "ERR", repr(e))
        return None

a = show("extlibA", r"ext/extlibA/ext_meta.parquet")
b = show("extlib2", r"ext/extlib2/ext2_meta.parquet")
c = show("massbank_spec", r"ext/massbank/spectra.parquet")
d = show("massbank_struct", r"ext/massbank/structures_with_fingerprints.parquet")
print("== BUILD.json"); print(open(r"ext/extlibA/BUILD.json").read())
print("== ext2 summary"); print(open(r"ext/extlib2/ext2_summary.json").read())
