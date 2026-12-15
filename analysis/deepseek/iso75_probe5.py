import sys
print(sys.version)
try:
    import rdkit
    print("rdkit", rdkit.__version__)
    from rdkit import Chem
    from rdkit.Chem import rdFMCS, rdMolDescriptors
    print("ok", Chem.MolFromSmiles("CCO").GetNumAtoms())
    from rdkit.Chem import RDConfig
    import os
    print("contrib", RDConfig.RDContribDir, os.path.exists(os.path.join(RDConfig.RDContribDir, "NP_Score")))
except Exception as e:
    print("ERR", repr(e))
