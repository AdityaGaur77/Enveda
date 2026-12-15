import sys
print(sys.version)
try:
    import rdkit, pandas, numpy
    print('rdkit', rdkit.__version__, 'pandas', pandas.__version__)
except Exception as e:
    print('ERR', type(e).__name__, e)
