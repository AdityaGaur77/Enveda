import importlib

ok = []
for m in ["torch", "rdkit", "pandas", "numpy", "pyarrow", "einops", "dgl", "pygmtools", "h5py"]:
    try:
        importlib.import_module(m)
        ok.append(m)
    except Exception as e:
        print(f"{m}: MISSING ({type(e).__name__}: {str(e)[:60]})")
print("OK:", ok)
import torch
print("torch", torch.__version__)
