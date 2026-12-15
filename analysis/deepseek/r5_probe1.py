import sys, json
import numpy as np, pandas as pd

def main():
    print("py", sys.version)
    try:
        import torch
        print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    except Exception as e:
        print("torch ERR", repr(e))
    try:
        import rdkit
        print("rdkit", rdkit.__version__)
    except Exception as e:
        print("rdkit ERR", repr(e))
    p = r"ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet"
    d = pd.read_parquet(p)
    print("pool", d.shape, d.columns.tolist())
    print(d.head(3).to_string())
    b = pd.read_parquet(r"analysis/deepseek/work/big_depth_population.parquet")
    print("pop", b.shape, b.columns.tolist())
    print(b.head(2).to_string())
    s = pd.read_parquet(r"analysis/deepseek/work/big_depth_tims_spectra.parquet")
    print("spec", s.shape, s.columns.tolist())

main()
