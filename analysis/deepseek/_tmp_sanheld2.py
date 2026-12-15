import pandas as pd, numpy as np, os, json, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
RDLogger.DisableLog('rdApp.*')
base=r'C:/Users/adity/Downloads/Enveda'
# sanpier val keys
man=pd.read_parquet(os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet'))
man=man.drop_duplicates('key')
san_val=set(man.loc[man['split'].isin(['validation','test']),'key'].astype(str))

# jnliang excluded scaffolds from mini (the 116 excluded mols)
meta=np.load(os.path.join(base,'analysis/deepseek/r5train/mini/data/timnp_cv500_meta.npz'), allow_pickle=True)
mol_meta=pd.read_parquet(os.path.join(base,'analysis/deepseek/r5train/mini/data/mol_meta.parquet'))
ex=meta['train_exclude_mask']
excluded_scaffolds=set(mol_meta.loc[ex,'scaffold'].astype(str))
cv_train_scaffolds=set(mol_meta.loc[meta['cv_train_mask'],'scaffold'].astype(str))
print('excluded scaffolds',len(excluded_scaffolds),'cv_train scaffolds',len(cv_train_scaffolds))

# load timsTOF san-val spectra (sample)
pf=pq.ParquetFile(os.path.join(base,'data/train.parquet'))
cols=['inchikey14','ingest_lib','instrument_type','normalized_smiles','precursor_mz','adduct','ionization_mode','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
rows=[]
for rg in range(pf.metadata.num_row_groups):
    df=pf.read_row_group(rg, columns=cols).to_pandas()
    df=df[df['inchikey14'].isin(san_val)]
    df=df[df['instrument_type']=='timsTOF']
    df=df[df['ingest_lib'].isin(['enveda-180','enveda-np-examples'])]
    if len(df): rows.append(df)
spec=pd.concat(rows,ignore_index=True)
print('spec rows',len(spec),'mols',spec['inchikey14'].nunique())

# one query per mol
qrows=[]; spec_rows=[]
rng=np.random.default_rng(20261208)
mols = list(spec.groupby('inchikey14'))
rng.shuffle(mols)
for ik14,g in mols:
    smi=str(g['normalized_smiles'].iloc[0])
    m=Chem.MolFromSmiles(smi)
    if m is None: continue
    scaf=MurckoScaffoldSmiles(mol=m)
    formula=rdMolDescriptors.CalcMolFormula(m)
    mass=rdMolDescriptors.CalcExactMolWt(m)
    can=Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    # jnliang status
    in_excluded_scaf = scaf in excluded_scaffolds
    in_cv_train_scaf = scaf in cv_train_scaffolds
    # we want NOT in jnliang cv_train_mask training. 
    # If scaffold is in cv_train_scaffolds -> it was in cv_train (bad)
    # If scaffold is in excluded_scaffolds -> excluded from cv_train (good)
    # If unknown -> unknown
    if in_cv_train_scaf:
        jnliang_status='cv_train_scaffold' # bad
    elif in_excluded_scaf:
        jnliang_status='excluded_scaffold' # good
    else:
        jnliang_status='unknown'
    qrows.append(dict(key=ik14,smiles=can,formula=formula,exact_mass=mass,scaffold=scaf,
                      jnliang_status=jnliang_status,ingest_libs=','.join(sorted(g['ingest_lib'].unique())),
                      n_spectra=len(g)))
    # keep spectra for selected later
    for _,sr in g.head(3).iterrows():
        ce=sr['collision_energy_ev']
        if isinstance(ce,(list,np.ndarray)): ce=float(ce[0]) if len(ce) else 0.0
        elif ce is None or (isinstance(ce,float) and np.isnan(ce)): ce=0.0
        else:
            try: ce=float(ce)
            except: ce=0.0
        spec_rows.append(dict(key=ik14,precursor_mz=float(sr['precursor_mz']),adduct=str(sr['adduct']),
                              pol=str(sr['ionization_mode']),collision_energy_ev=float(ce),
                              mzs=np.asarray(sr['ms2_mzs'],dtype=np.float32),
                              its=np.asarray(sr['ms2_normalized_intensities'],dtype=np.float32)))
qdf=pd.DataFrame(qrows)
print('total san-val timsTOF mols',len(qdf))
print(qdf['jnliang_status'].value_counts().to_dict())
# prefer excluded_scaffold, then unknown (but unknown is risky); take excluded first
good=qdf[qdf['jnliang_status']=='excluded_scaffold']
unk=qdf[qdf['jnliang_status']=='unknown']
bad=qdf[qdf['jnliang_status']=='cv_train_scaffold']
print('good/excluded',len(good),'unknown',len(unk),'cv_train',len(bad))
# build a 80-mol set: all excluded + sample unknown to reach >=60
sel=pd.concat([good, unk.head(max(0,80-len(good)))], ignore_index=True)
if len(sel)<60:
    sel=pd.concat([good, unk], ignore_index=True)
print('selected',len(sel), sel['jnliang_status'].value_counts().to_dict())
sel.to_parquet(os.path.join(base,'analysis/deepseek/work/r10_sanval_queries.parquet'), index=False)
sel_keys=set(sel['key'])
sp_df=pd.DataFrame([r for r in spec_rows if r['key'] in sel_keys])
sp_df.to_parquet(os.path.join(base,'analysis/deepseek/work/r10_sanval_spectra.parquet'), index=False)
print('saved queries',len(sel),'spectra',len(sp_df))
