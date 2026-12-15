import sys
try:
    import rdkit
    print("rdkit", rdkit.__version__, sys.executable)
except Exception as e:
    print("no rdkit", repr(e), sys.executable)
try:
    import numba
    print("numba", numba.__version__)
except Exception as e:
    print("no numba", repr(e))
