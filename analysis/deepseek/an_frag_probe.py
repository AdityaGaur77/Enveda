"""Probe: are 1-bond FragmentOnBonds pieces usable as substructure queries?"""
import re
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

SMI = "NC(=O)Cc1ccc(NC2CC(=O)N(CCc3ccccc3F)C2=O)cc1"
mol = Chem.MolFromSmiles(SMI)
print("heavy", mol.GetNumHeavyAtoms())
ok = bad = 0
for b in mol.GetBonds():
    if b.GetBondType() != Chem.BondType.SINGLE:
        continue
    try:
        pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False),
                                  asMols=True, sanitizeFrags=True)
    except Exception as e:
        print("fragfail", e)
        continue
    for p in pieces:
        if p.GetNumHeavyAtoms() < 3:
            continue
        smi = Chem.MolToSmiles(p)
        hit = mol.HasSubstructMatch(p)
        ok += hit
        bad += (not hit)
        print(f"  atoms {p.GetNumHeavyAtoms():2d} match={hit} smi={smi}")
print("self-match ok", ok, "bad", bad)

# does a query built from SMARTS without H counts match a substituted analogue?
sub = Chem.MolFromSmiles("c1ccccc1CC")
print("phenyl-ethyl in parent:", mol.HasSubstructMatch(sub))
print("in toluene:", Chem.MolFromSmiles("Cc1ccccc1").HasSubstructMatch(Chem.MolFromSmiles("c1ccccc1")))
core = Chem.MolFromSmiles("c1ccccc1")
print("phenyl query matches fluorophenyl part:", mol.HasSubstructMatch(core))

# SMARTS fallback
for p in Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [mol.GetBonds()[3].GetIdx()], addDummies=False),
                          asMols=True, sanitizeFrags=True):
    if p.GetNumHeavyAtoms() < 3:
        continue
    s = Chem.MolToSmarts(p)
    print("smarts:", s, "match:", mol.HasSubstructMatch(p))
