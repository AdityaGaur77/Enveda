import sys, collections
sys.path.insert(0, 'analysis/deepseek/ideas2/dsr')
from rdkit import Chem
from prior_corpus import mol_keys

pairs = [
    ('3-OH flavone', 'Oc1cc2c(cc1)oc(-c1ccccc1)cc2=O'),   # 3-hydroxyflavone
    ('7-OH flavone', 'Oc1ccc2c(c1)oc(-c1ccccc1)cc2=O'),
    ('5-OH flavone', 'O=c1cc(-c2ccccc2)oc2cc(O)ccc12'),
    ('catechol 1,2', 'Oc1ccccc1O'),
    ('resorcinol 1,3', 'Oc1cccc(O)c1'),
]
for name, smi in pairs:
    m = Chem.MolFromSmiles(smi)
    print(name, mol_keys(m))
