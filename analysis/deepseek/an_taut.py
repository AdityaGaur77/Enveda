"""AN_TAUT: how often do distinct pool keys (InChIKey14) collapse to one metric key (taut-canon InChIKey14)?
Sample = all members of random formulas with 2..400 members (lists are same-formula heavy). Output work/an_taut.json"""
import json, random, numpy as np, pandas as pd
from multiprocessing import Pool
def mk(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    global TE
    if 'TE' not in globals(): TE = rdMolStandardize.TautomerEnumerator()
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try: return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception: return None
if __name__ == '__main__':
    p = pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'src'])
    g = p.groupby('formula').size(); fs = g[(g >= 2) & (g <= 400)].index.tolist()
    random.seed(0); pick = set(random.sample(fs, 600)); s = p[p.formula.isin(pick)].drop_duplicates('key').copy()
    with Pool(12) as pool: s['mkey'] = pool.map(mk, s.smiles.tolist(), chunksize=64)
    s = s.dropna(subset=['mkey'])
    c = s.groupby('mkey').key.nunique()
    coll = c[c > 1]
    fam = s.groupby('formula').apply(lambda d: d.key.nunique() - d.mkey.nunique())
    out = dict(formulas=len(pick), members=len(s), metric_keys=int(len(c)), keys_lost=int((c - 1).sum()),
               frac_members_redundant=round(float((c - 1).sum() / len(s)), 4),
               frac_formulas_with_collision=round(float((fam > 0).mean()), 3),
               examples=[s[s.mkey == k][['key', 'smiles', 'src']].values.tolist() for k in coll.index[:4]])
    json.dump(out, open('analysis/deepseek/work/an_taut.json', 'w'), indent=1); print(json.dumps(out, indent=1)[:1800])
