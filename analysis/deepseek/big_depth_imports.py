import sys
print(sys.version)
for name in ["numpy", "pandas", "rdkit", "torch"]:
    try:
        m = __import__(name)
        print(name, getattr(m, "__version__", "ok"), m.__file__)
    except Exception as e:
        print(name, "FAIL", repr(e))
