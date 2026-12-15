import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
POP = f"{R}/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
PC = f"{R}/ext/ahmedberatozer__casmi26-pubchem-tier"
ik = np.load(f"{POP}/pc_ik14.npy", mmap_mode="r")
print("pc_ik14", ik.shape, ik.dtype)
s = [ik[i] for i in range(0, 5)]
print("sample", s)
nonempty = np.array([bool(str(x).strip()) for x in ik[:100000]])
print("nonempty fraction (first 100k)", float(nonempty.mean()))
print("unique (first 100k)", len(set(str(x) for x in ik[:100000])))
# tier smiles for one query
mass = np.load(f"{PC}/pc_mass.npy", mmap_mode="r")
off = np.load(f"{PC}/pc_off.npy", mmap_mode="r")
buf = np.load(f"{PC}/pc_smiles.npy", mmap_mode="r")
print("pc_mass", mass.shape, mass[:3])
