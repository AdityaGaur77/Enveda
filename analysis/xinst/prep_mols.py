"""Cross-instrument transfer study, step 1: molecules + scaffold split.

Molecules = metric keys (train_structs.key, stereo-stripped tautomer-canonical IK14) that have Enveda timsTOF spectra
(instr family 0) AND a non-timsTOF spectrum of the same adduct in data/train.parquet (work/cache).
Query unit = one molecule x its main adduct ([M+H]+ if shared, else the shared adduct with most timsTOF spectra).
Split by Bemis-Murcko scaffold (acyclic = own group): NP-example scaffolds (lib 9) 80% test / 10 train / 10 dev,
others 60 / 15 / 25.  Out: work/xinst/units.parquet

work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/xinst/prep_mols.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
R = 'C:/Users/adity/Downloads/Enveda'
W = f'{R}/work/xinst'


def scaf(smi, key):
    try:
        m = Chem.MolFromSmiles(smi)
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        return s if s else 'acyc:' + key
    except Exception:
        return 'bad:' + key


def main():
    m = pd.read_parquet(f'{R}/work/cache/spec_meta.parquet', columns=['adduct', 'sid', 'lib', 'instr'])
    s = pd.read_parquet(f'{R}/work/cache/train_structs.parquet', columns=['sid', 'key', 'smiles'])
    m['key'] = s.set_index('sid').key.reindex(np.arange(s.sid.max() + 1)).values[m.sid.values]
    t = m[m.instr == 0]; o = m[m.instr != 0]
    tc = t.groupby(['key', 'adduct']).size().rename('n_tims').reset_index()
    oc = o.groupby(['key', 'adduct']).size().rename('n_other').reset_index()
    b = tc.merge(oc, on=['key', 'adduct'])
    b['pref'] = (b.adduct == '[M+H]+').astype(int)
    b = b.sort_values(['key', 'pref', 'n_tims'], ascending=[True, False, False]).drop_duplicates('key')
    npk = set(m[m.lib == 9].key)
    b['np'] = b.key.isin(npk)
    smi = s.drop_duplicates('key').set_index('key').smiles
    b['smiles'] = smi.reindex(b.key).values
    b['scaf'] = [scaf(x, k) for x, k in zip(b.smiles, b.key)]
    rng = np.random.default_rng(20261108)
    g = b.groupby('scaf').np.any()
    split = {}
    for sc, isnp in g.items():
        u = rng.random()
        if isnp:
            split[sc] = 'test' if u < 0.8 else ('train' if u < 0.9 else 'dev')
        else:
            split[sc] = 'train' if u < 0.6 else ('dev' if u < 0.75 else 'test')
    b['split'] = b.scaf.map(split)
    b = b.drop(columns='pref').reset_index(drop=True)
    b['uid'] = np.arange(len(b))
    b.to_parquet(f'{W}/units.parquet', index=False)
    print(len(b), 'units'); print(pd.crosstab(b.split, b.np)); print(b.adduct.value_counts().head())


if __name__ == '__main__':
    main()
