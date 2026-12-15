import sys
print(sys.version)
for m in ("numpy", "pandas", "sklearn", "lightgbm", "scipy", "torch"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as exc:
        print(m, "MISSING", type(exc).__name__, exc)
