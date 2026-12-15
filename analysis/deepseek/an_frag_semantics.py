from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

mol = Chem.MolFromSmiles("Nc1ccc(cc1)S(=O)(=O)N1CCN(CC1)C(=O)c1ccccc1")
frags = []
for b in mol.GetBonds():
    if b.GetBondType() != Chem.BondType.SINGLE:
        continue
    for p in Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False), asMols=True):
        if p.GetNumHeavyAtoms() >= 6:
            frags.append(p)
print("n frags", len(frags))
for p in frags[:4]:
    print(Chem.MolToSmiles(p), round(rdMolDescriptors.CalcExactMolWt(p), 4),
          "self", mol.HasSubstructMatch(p),
          "explicitH", [a.GetNumExplicitHs() for a in p.GetAtoms() if a.GetNumExplicitHs()][:3],
          "radical", [a.GetNumRadicalElectrons() for a in p.GetAtoms() if a.GetNumRadicalElectrons()][:3])

# extra substituent at the cut position: should still contain the skeleton
big = Chem.MolFromSmiles("Nc1ccc(cc1)S(=O)(=O)N1CCN(CC1)C(=O)c1ccccc1C")
print("super", big.HasSubstructMatch(frags[0]))
small = Chem.MolFromSmiles("c1ccccc1")
print("small", small.HasSubstructMatch(frags[0]))
