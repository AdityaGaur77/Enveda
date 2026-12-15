import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
t0 = time.time()
print("importing pandas...", flush=True)
import pandas as pd

print(f"pandas {pd.__version__} imported in {time.time()-t0:.1f}s", flush=True)
t1 = time.time()
m = pd.read_csv(r"C:/Users/adity/Downloads/Enveda/ext/massspecgym/MassSpecGym.tsv", sep="\t", usecols=["inchikey", "fold"])
print(f"tsv read in {time.time()-t1:.1f}s, rows {len(m)}", flush=True)
