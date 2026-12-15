import sys
print(sys.version)
try:
    import torch
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
except Exception as e:
    print("torch missing:", e)
try:
    import rdkit
    print("rdkit", rdkit.__version__)
except Exception as e:
    print("rdkit missing:", e)
try:
    import pyarrow, pandas
    print("pandas", pandas.__version__, "pyarrow", pyarrow.__version__)
except Exception as e:
    print("pandas missing:", e)
