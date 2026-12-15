import sys
print(sys.version)
try:
    import rdkit; print('rdkit', rdkit.__version__)
except Exception as e: print('no rdkit', e)
try:
    import sklearn; print('sklearn', sklearn.__version__)
except Exception as e: print('no sklearn', e)
try:
    import lightgbm; print('lightgbm', lightgbm.__version__)
except Exception as e: print('no lightgbm', e)
try:
    import pandas, numpy, pyarrow; print('pandas', pandas.__version__, 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__)
except Exception as e: print('no core', e)
