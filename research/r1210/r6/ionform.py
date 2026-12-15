"""Own idea (R6): ion-form fingerprint. In the Enveda protocol (same instrument and pipeline as test) which ion forms a
molecule shows depends on its groups: [M-H]- needs an acidic H, [M+H]+ likes a basic site. Check the signal on the two
in-house sets (enveda-np-examples, enveda-180): P(form seen | group present) vs P(form seen | group absent)."""
import pyarrow.parquet as pq, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
t=pq.read_table('data/train.parquet',columns=['ingest_lib','inchikey14','normalized_smiles','adduct','ionization_mode']).to_pandas()
t=t[t.ingest_lib.isin(['enveda-np-examples','enveda-180'])]
SM={'acid':'[CX3](=O)[OX2H1,OX1-]','phenol':'c[OX2H1]','basicN':'[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N#*);!$(N=*)]',
    'anyOH':'[OX2H1]','sulfo':'S(=O)(=O)[OX2H1,OX1-]'}
P={k:Chem.MolFromSmarts(v) for k,v in SM.items()}
rows=[]
for (lib,k),g in t.groupby(['ingest_lib','inchikey14']):
    m=Chem.MolFromSmiles(g.normalized_smiles.iloc[0])
    if m is None: continue
    d=dict(lib=lib,k=k,n=len(g),pos=(g.ionization_mode.str.lower().str.startswith('pos')).any(),neg=(g.ionization_mode.str.lower().str.startswith('neg')).any())
    for a in ['[M+H]+','[M+Na]+','[M+NH4]+','[M-H]-','[M+Cl]-','[M+CH2O2-H]-','[M-H2O+H]+']: d[a]=(g.adduct==a).any()
    for nm,p in P.items(): d[nm]=m.HasSubstructMatch(p)
    d['acidic']=d['acid'] or d['phenol'] or d['sulfo']
    rows.append(d)
D=pd.DataFrame(rows)
print(D.groupby('lib')[['pos','neg']].mean().round(2), D.lib.value_counts().to_dict())
print('adduct counts:', t.adduct.value_counts().head(10).to_dict())
for lib,g in D.groupby('lib'):
    print(f'\n== {lib} ({len(g)} mols)')
    for grp,forms in (('acidic',['[M-H]-','[M+Cl]-','neg']),('acid',['[M-H]-','[M+Cl]-']),('basicN',['[M+H]+','[M+Na]+','[M+NH4]+']),('anyOH',['[M+Cl]-','[M-H]-'])):
        for f in forms:
            a=g[g[grp]][f].mean(); b=g[~g[grp]][f].mean()
            print(f'  P({f:12s}| {grp:6s}) {a:.2f} (n={g[grp].sum():3d})  vs no-{grp} {b:.2f} (n={(~g[grp]).sum():3d})')
D.to_parquet('research/r1210/r6/ionform_mols.parquet')
