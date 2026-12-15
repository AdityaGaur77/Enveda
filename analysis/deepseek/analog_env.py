import sys
print(sys.version)
try:
    import rdkit
    print("rdkit", rdkit.__version__)
except Exception as e:
    print("rdkit FAIL", e)
try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch FAIL", e)
try:
    import numba
    print("numba", numba.__version__)
except Exception as e:
    print("numba FAIL", e)
try:
    import scipy
    print("scipy", scipy.__version__)
except Exception as e:
    print("scipy FAIL", e)
