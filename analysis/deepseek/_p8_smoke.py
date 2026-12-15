import json, os, sys, time
import pandas as pd, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

R = r'C:\Users\adity\Downloads\Enveda'
j = json.load(open(os.path.join(R,'work/isobench/bench.json')))
print('isobench', len(j))
nt = 0; ranks = []
for m in j:
    tr = [i for i,c in enumerate(m['cands']) if c.get('truth')]
    if tr: nt += 1; ranks.append(tr[0])
print('truth in cands', nt, 'missing', len(j)-nt)
print('truth rank dist', np.percentile(ranks,[10,25,50,75,90]).round(1) if ranks else None)
print('n cands dist', np.percentile([len(m['cands']) for m in j],[5,50,95]))
print('libs', pd.Series([m['lib'] for m in j]).value_counts().to_dict())
# formula of truth vs cands
m0 = j[0]
print('spec keys', list(m0['spectra'][0].keys()))
print('n spectra', len(m0['spectra']))

# --- env multiset + morgan
def envfp(mol, radius):
    return rdMolDescriptors.GetMorganFingerprint(mol, radius, useCounts=True, useChirality=False)
def tt(a,b):
    A = rdMolDescriptors.GetMorganFingerprintAsBitVect(a, 2, nBits=2048)
    B = rdMolDescriptors.GetMorganFingerprintAsBitVect(b, 2, nBits=2048)
    return DataStructs.TanimotoSimilarity(A,B)
def murcko(mol):
    return Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(mol)) ) # placeholder
from rdkit.Chem.Scaffolds import MurckoScaffold
def scaf(mol):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

# find a record with truth and >=2 cands
for m in j:
    tr=[i for i,c in enumerate(m['cands']) if c.get('truth')]
    if tr and len(m['cands'])>=3:
        T=Chem.MolFromSmiles(m['truth_smiles'])
        print('truth', Chem.MolToSmiles(T), 'formula', rdMolDescriptors.CalcMolFormula(T))
        for c in m['cands'][:3]:
            C=Chem.MolFromSmiles(c['smiles'])
            print(' cand', c['truth'], round(tt(T,C),3), 'scaf', scaf(T)==scaf(C),
                  'env1', dict(envfp(T,1))==dict(envfp(C,1)),
                  'env2', dict(envfp(T,2))==dict(envfp(C,2)),
                  rdMolDescriptors.CalcMolFormula(C))
        break
