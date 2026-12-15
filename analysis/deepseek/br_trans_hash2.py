import pandas as pd, hashlib
ids = list(pd.read_csv('data/sample_submission.csv').molecule_id)
idset = set(ids)
d = pd.read_parquet('data/enveda-180-filtered.parquet', columns=['inchikey','smiles','title'])
keys = d.inchikey.dropna().unique()
smis = d.smiles.dropna().unique()
titles = d.title.dropna().unique()
print('keys', len(keys), 'smis', len(smis), 'titles', len(titles))
for tag, vals in (('inchikey', keys), ('smiles', smis), ('title', titles)):
    for alg in ('md5','sha1','sha256','blake2b'):
        for L in (6,7,8):
            table = {}
            for v in vals:
                h = getattr(hashlib, alg)(v.encode()).hexdigest()
                table.setdefault('m_' + h[:L], []).append(v)
            n = sum(1 for c in ids if c in table)
            if n > 5:
                print(tag, alg, L, n)
