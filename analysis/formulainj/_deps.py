import sys
for m in ('numpy', 'pandas', 'rdkit'):
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', '?'))
    except Exception as exc:
        print(m, 'MISSING', exc)
print(sys.version)
