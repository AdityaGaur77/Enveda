import pandas as pd, numpy as np, os, pyarrow.parquet as pq
base=r'C:/Users/adity/Downloads/Enveda'
# sanpier splits
man=pd.read_parquet(os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet'))
man=man.drop_duplicates('key')
san_val=set(man.loc[man['split'].isin(['validation','test']),'key'].astype(str))
san_train=set(man.loc[man['split']=='train','key'].astype(str))
print('san val/test keys',len(san_val))

# our 104 queries
q=pd.read_parquet(os.path.join(base,'analysis/deepseek/work/r8_tims_queries.parquet'))
qkeys=set(q['key'].astype(str))
print('our 104 in san_val',len(qkeys&san_val),'in san_train',len(qkeys&san_train))

# find timsTOF molecules in train.parquet that are in sanpier val/test
pf=pq.ParquetFile(os.path.join(base,'data/train.parquet'))
cols=['inchikey14','ingest_lib','instrument_type','normalized_smiles','precursor_mz','adduct','ionization_mode','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
rows=[]
for rg in range(pf.metadata.num_row_groups):
    df=pf.read_row_group(rg, columns=cols).to_pandas()
    df=df[df['inchikey14'].isin(san_val)]
    df=df[df['instrument_type']=='timsTOF']
    df=df[df['ingest_lib'].isin(['enveda-180','enveda-np-examples'])]
    if len(df): rows.append(df[['inchikey14','ingest_lib','instrument_type','normalized_smiles','precursor_mz','adduct','ionization_mode','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']])
    if (rg+1)%20==0: print('rg',rg+1,'rows',sum(len(x) for x in rows))
spec=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
print('timsTOF san-val/test spectra',len(spec),'mols',spec['inchikey14'].nunique() if len(spec) else 0)
if len(spec):
    print(spec['ingest_lib'].value_counts().to_dict())
    print(spec['adduct'].value_counts().head().to_dict())
