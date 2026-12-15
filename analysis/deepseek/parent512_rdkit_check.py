import sys
sys.path.insert(0, r"ext/ahmedberatozer__casmi26-v3-models/code")
try:
    import rdkit
    from rdkit import Chem
    print("rdkit", rdkit.__version__)
    from casmi import derive
    print("derive ok; transforms", len(derive._TRANSFORMS))
    m = Chem.MolFromSmiles("c1ccccc1O")
    out = derive.apply_transform(m, "methyl_O") if hasattr(derive, "apply_transform") else None
    print("apply_transform ->", out)
except Exception as e:
    import traceback; traceback.print_exc()
