import sys
print(sys.version)
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
except Exception as e:
    print('torch ERR', repr(e))
try:
    import rdkit
    print('rdkit', rdkit.__version__)
except Exception as e:
    print('rdkit ERR', repr(e))
try:
    import numba
    print('numba', numba.__version__)
except Exception as e:
    print('numba ERR', repr(e))
