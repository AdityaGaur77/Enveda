import sys
print(sys.version)
for m in ["numpy", "pandas", "sklearn", "rdkit", "lightgbm", "scipy"]:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", e)
import os
print("cwd", os.getcwd())
