import json, collections
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as md
RDLogger.DisableLog('rdApp.*')

p = json.load(open('work/p524_out/eng_lists.json'))
print('type', type(p).__name__)
if isinstance(p, dict):
    print('keys', list(p)[:6], 'n=', len(p))
    k0 = list(p)[0]
    print('sample', k0, type(p[k0]).__name__, str(p[k0])[:300])
elif isinstance(p, list):
    print('len', len(p), 'sample', str(p[0])[:300])

# candidate_audit
a = json.load(open('work/p524_out/candidate_audit.json'))
print('audit keys', list(a)[:12] if isinstance(a, dict) else type(a).__name__)
