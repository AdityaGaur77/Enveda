import numpy as np
import pyarrow.parquet as pq

print("test cols", pq.read_schema(r"data/test.parquet").names)
a = np.load(r"ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy", mmap_mode="r")
b = np.load(r"ext/ahmedberatozer__casmi26-pubchem-tier/pc_mass.npy", mmap_mode="r")
print("ik14", a.shape, a.dtype, a[:3])
print("mass", b.shape, b.dtype, b[:3])
