import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
print("rdkit version:", rdkit.__version__)

TE = rdMolStandardize.TautomerEnumerator()

def canon14(s, strip_stereo=True):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    if strip_stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]

def raw14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m else None

print("\n--- 1. scorer regression pair: stereo-pinned tautomer ---")
a = 'C=C(C)C1CCC2CCC(=O)C=C2C1'
b = 'C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1'
print("pair:", a, "|", b)
print("  raw a, b           :", raw14(a), raw14(b))
print("  canon WITH stereo  :", canon14(a, False), canon14(b, False))
print("  canon NO stereo    :", canon14(a, True), canon14(b, True))

print("\n--- 2. protomer / charge variants (canonical, stereo stripped) ---")
pairs = [
    ("acetic acid / acetate", "CC(=O)O", "CC(=O)[O-]"),
    ("amine / ammonium", "NCCc1ccc(O)cc1", "[NH3+]CCc1ccc(O)cc1"),
    ("zwitterion glycine", "NCC(=O)O", "[NH3+]CC(=O)[O-]"),
    ("phenol / phenoxide", "Oc1ccccc1", "[O-]c1ccccc1"),
    ("acid / zwitterion pair from scorer docstring", "C(=O)O", "C(=O)[O-]"),
    ("imidazole / imidazolium", "c1cnc[nH]1", "c1cnc[nH+]1"),  # may not parse as written
    ("N-oxide vs amine (different composition)", "CN(C)C", "C[N+](C)(C)[O-]"),
]
for name, s1, s2 in pairs:
    k1, k2 = canon14(s1), canon14(s2)
    print(f"  {name:45s} {str(k1)} vs {str(k2)}  same={k1==k2}")

print("\n--- 3. tautomer pairs (canonical, stereo stripped) ---")
taut = [
    ("keto / enol (2,4-pentanedione)", "CC(=O)CC(=O)C", "CC(O)=CC(=O)C"),
    ("amide / imidic acid", "CC(=O)N", "CC(O)=N"),
    ("2-hydroxypyridine / 2-pyridone", "Oc1ccccn1", "O=c1cccc[nH]1"),
    ("guanidine forms", "NC(=N)N", "NC(=N)N"),
    ("nitro / aci-nitro", "Cc1ccc(cc1)[N+](=O)[O-]", "Cc1ccc(cc1)N(=O)=O"),
]
for name, s1, s2 in taut:
    k1, k2 = canon14(s1), canon14(s2)
    print(f"  {name:45s} {str(k1)} vs {str(k2)}  same={k1==k2}")
