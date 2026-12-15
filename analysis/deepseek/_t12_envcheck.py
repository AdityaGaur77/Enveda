import sys
print(sys.version)
for m in ("numpy", "pandas", "pyarrow", "rdkit"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(m, "FAIL", repr(e))
