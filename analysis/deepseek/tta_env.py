import sys, json
print(sys.version)
for m in ('torch', 'rdkit', 'numpy', 'pandas'):
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', '?'))
    except Exception as e:
        print(m, 'MISSING', e)
