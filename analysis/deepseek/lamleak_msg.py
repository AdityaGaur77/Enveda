"""MassSpecGym.tsv: fold distribution, InChIKey formatting, unique structure counts."""
import pandas as pd

p = 'ext/massspecgym/MassSpecGym.tsv'
df = pd.read_csv(p, sep='\t', usecols=['identifier', 'smiles', 'inchikey', 'fold', 'instrument_type'], low_memory=False)
print('rows', len(df), 'cols', list(df.columns))
print('\nfold counts:\n', df.fold.value_counts(dropna=False).to_string())
ik = df.inchikey.dropna().astype(str)
print('\ninchikey length distribution:\n', ik.str.len().value_counts().to_string())
print('\nsample inchikeys:', ik.head(3).tolist())
print('sample smiles :', df.smiles.head(2).tolist())
print('\nunique full keys', ik.nunique())
print('unique 14-prefix', ik.str[:14].nunique())
print('\nunique 14-prefix by fold:')
print(df.assign(k14=df.inchikey.astype(str).str[:14]).groupby('fold').k14.nunique().to_string())
print('\ninstrument types:', df.instrument_type.value_counts().head(8).to_dict())
print('\nrows with missing key:', int(df.inchikey.isna().sum()))
