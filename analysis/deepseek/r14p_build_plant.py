import pandas as pd, gzip, os, numpy as np

base = r'C:\Users\adity\Downloads\Enveda\ext\lotus'
p = os.path.join(base, '230106_frozen_metadata.csv.gz')
cols = ['structure_inchikey', 'structure_smiles', 'structure_molecular_formula',
        'structure_taxonomy_npclassifier_01pathway',
        'structure_taxonomy_npclassifier_02superclass',
        'structure_taxonomy_npclassifier_03class',
        'organism_name', 'organism_taxonomy_01domain', 'organism_taxonomy_02kingdom',
        'organism_taxonomy_03phylum', 'organism_taxonomy_04class']
df = pd.read_csv(p, usecols=cols, compression='gzip', low_memory=False)
print('rows', len(df))
print(df.head(3).to_string()[:1200])
print()
print('domain counts'); print(df['organism_taxonomy_01domain'].value_counts(dropna=False).head(10))
print('kingdom counts'); print(df['organism_taxonomy_02kingdom'].value_counts(dropna=False).head(15))
print('phylum top'); print(df['organism_taxonomy_03phylum'].value_counts(dropna=False).head(20))
print('pathway'); print(df['structure_taxonomy_npclassifier_01pathway'].value_counts(dropna=False).head(20))
print('superclass'); print(df['structure_taxonomy_npclassifier_02superclass'].value_counts(dropna=False).head(20))
df.to_pickle(os.path.join(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work', 'r14p_lotus_meta.pkl'))
