from rdkit import Chem
pt = Chem.GetPeriodicTable()
for z in (1, 6, 7, 8, 15, 16, 9, 17, 35):
    print(z, pt.GetMostCommonIsotopeMass(z), pt.GetAtomicWeight(z))
m = Chem.AddHs(Chem.MolFromSmiles("CO"))
for a in m.GetAtoms():
    print(a.GetSymbol(), a.GetAtomicNum(), a.GetMass(), a.GetIsotope())
