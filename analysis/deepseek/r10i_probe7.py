import sys
try:
    import rdkit; print('rdkit', rdkit.__version__)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors, Descriptors
    m=Chem.MolFromSmiles('C1=CC=CC=C1')
    print('formula', rdMolDescriptors.CalcMolFormula(m), 'mw', Descriptors.ExactMolWt(m))
except Exception as e:
    print('ERR', type(e).__name__, e)
print(sys.version)
