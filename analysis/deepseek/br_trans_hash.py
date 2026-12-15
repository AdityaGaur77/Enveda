import pandas as pd, hashlib
ids = set(pd.read_csv('data/sample_submission.csv').molecule_id)
print(len(ids), list(ids)[:5])
d = pd.read_parquet('data/enveda-180-filtered.parquet', columns=['inchikey','smiles','formula','instrument_type'])
print(d.shape)
keys = d.inchikey.dropna().unique()
smis = d.smiles.dropna().unique()
print('unique keys', len(keys), 'smiles', len(smis))
def hits(vals, tag):
    found = {}
    for v in vals:
        for alg in ('md5','sha1','sha256'):
            h = getattr(hashlib, alg)(v.encode()).hexdigest()
            for L in (6,8,10,12):
                c = 'm_' + h[:L]
                if c in ids: found.setdefault(c, []).append((tag, alg, L, v))
    return found
h1 = hits(keys, 'inchikey')
print('inchikey hits', len(h1))
for k, v in list(h1.items())[:5]: print(k, v)
h2 = hits(smis, 'smiles')
print('smiles hits', len(h2))
for k, v in list(h2.items())[:5]: print(k, v)
