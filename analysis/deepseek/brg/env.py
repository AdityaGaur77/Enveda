import sys
print(sys.version)
import numpy, pandas
print('numpy', numpy.__version__, 'pandas', pandas.__version__)
try:
    import rdkit
    print('rdkit', rdkit.__version__)
except Exception as e:
    print('rdkit fail', e)
print(sys.executable)
