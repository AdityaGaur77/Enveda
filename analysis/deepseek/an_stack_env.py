import sys
print(sys.version)
for m in ["numpy", "pandas", "rdkit", "torch", "pyarrow", "scipy"]:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", repr(e)[:120])
import torch
print("threads", torch.get_num_threads())
