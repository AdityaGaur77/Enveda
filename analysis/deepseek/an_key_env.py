import sys
print(sys.version)
import rdkit
print("rdkit", rdkit.__version__)
try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch fail", repr(e))
