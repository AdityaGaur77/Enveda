import sys
print(sys.version, sys.executable)
for m in ("pandas", "numpy", "rdkit", "torch"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", e)
