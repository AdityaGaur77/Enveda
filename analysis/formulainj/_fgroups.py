from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rmd
from collections import defaultdict

S = [
 'CC1=CC=CC=C1O', 'CC1=CC=C(O)C=C1', 'CC1=CC(O)=CC=C1', 'CC1=C(O)C=CC=C1',
 'CCC1=CC=CC=C1O', 'CCC1=CC=C(O)C=C1', 'CCC1=CC(O)=CC=C1',
 'CCCC1=CC=CC=C1O', 'CCCC1=CC=C(O)C=C1',
 'C1=CC=C2C(=C1)CCCO2', 'C1=CC=C2C(=C1)CCOC2', 'C1=CC=C2C(=C1)COCC2',
 'OCC1=CC=CC=C1C', 'OCC1=CC=CC(C)=C1', 'OCC1=CC=C(C)C=C1', 'OCC1=CC(C)=CC=C1',
 'CC1CCCCC1O', 'CC1CCCC(O)C1', 'CC1CC(O)CCC1', 'CC1CCC(O)CC1',
 'C1CCCCC1O', 'OC1CCCCC1', 'CCCCCCC=O', 'CCCCCC(C)=O',
 'C[C@H](O)CCCCC', 'C[C@@H](O)CCCCC', 'CC(O)CCCCC', 'CCCCC(O)CC',
 'C1CCC(O)CC1', 'OC1CCCC1C', 'CC1CCCC1O', 'CC1CCC(O)C1',
 'COC1=CC=CC=C1C', 'COC1=CC=C(C)C=C1', 'CC1=CC=CC(OC)=C1', 'CCC1=CC=CC(OC)=C1',
 'O=C1CCCCC1', 'O=C1CCCC(C)C1', 'CC1CCCC(=O)C1', 'CC1CCC(=O)CC1',
]
g = defaultdict(list)
for s in S:
    m = Chem.MolFromSmiles(s)
    if m is None:
        print('BAD', s); continue
    g[rmd.CalcMolFormula(m)].append(s)
for f, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
    print(f, len(v))
    for x in v:
        print('   ', x, Chem.MolToSmiles(Chem.MolFromSmiles(x)))
