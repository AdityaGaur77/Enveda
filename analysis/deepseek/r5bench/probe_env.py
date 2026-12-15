import sys, json, os
print(sys.version)
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
except Exception as e:
    print('torch FAIL', e)
try:
    import rdkit
    print('rdkit', rdkit.__version__)
except Exception as e:
    print('rdkit FAIL', e)
try:
    import numpy, pandas
    print('numpy', numpy.__version__, 'pandas', pandas.__version__)
except Exception as e:
    print('np/pd FAIL', e)
