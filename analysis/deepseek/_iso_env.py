import sys
print(sys.version)
for mod in ("numpy", "rdkit", "pandas", "pyarrow"):
    try:
        m = __import__(mod)
        print(mod, getattr(m, "__version__", "ok"))
    except Exception as e:
        print(mod, "MISSING", e)
