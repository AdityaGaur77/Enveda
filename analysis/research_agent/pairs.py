# Count chemically typed pairs (sugar / acyl / methyl deltas) among enveda-np-examples truths,
# and whether the heavier one's MS2 shows the lighter one's [M+H]+ (in-source/aglycone ion).
import pyarrow.parquet as pq, pandas as pd, numpy as np, itertools
t = pq.read_table('data/train.parquet', columns=['ingest_lib','normalized_smiles','inchikey14','molecular_formula',
    'adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities'],
    filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas()
print('rows', len(t), 'mols', t.inchikey14.nunique())
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
m = t.drop_duplicates('inchikey14')[['inchikey14','normalized_smiles']].copy()
m['mol'] = m.normalized_smiles.map(Chem.MolFromSmiles); m['M'] = m.mol.map(ExactMolWt)
D = {'hexose':162.0528,'deoxyhex':146.0579,'pentose':132.0423,'glcA':176.0321,'CH2':14.0157,'O':15.9949,
     'acetyl':42.0106,'malonyl':86.0004,'coumaroyl':146.0368,'caffeoyl':162.0317,'galloyl':152.0110,'H2O':18.0106}
rows=[]
for a,b in itertools.combinations(range(len(m)),2):
    A,B=m.iloc[a],m.iloc[b]
    if A.M<B.M: A,B=B,A
    d=A.M-B.M
    for k,v in D.items():
        if abs(d-v)<0.003:
            sub = A.mol.HasSubstructMatch(B.mol)
            pk = t[(t.inchikey14==A.inchikey14)&(t.adduct=='[M+H]+')]
            hit = any(np.any(np.abs(np.asarray(z)-(B.M+1.00728))<0.01) for z in pk.ms2_mzs)
            rows.append((k,sub,hit))
r=pd.DataFrame(rows,columns=['delta','substruct','ms2_has_light_MH'])
print(r.groupby('delta').agg(n=('substruct','size'),sub=('substruct','mean'),pk=('ms2_has_light_MH','mean')))
print('mols in any substructure pair:', None)
