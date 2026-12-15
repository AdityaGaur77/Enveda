"""Truth sets for the genlib presence test + source flags.
Run: work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/genlib/prep_truths.py
Out: work/genlib/truths.parquet  (set, key=official metric key14, smiles, pik=plain InChIKey14, formula, flags)
     work/genlib/tay_coconut_pik.parquet (plain ik14 of the generator's COCONUT-2022 train80 / held20 splits)"""
from multiprocessing import Pool

import pandas as pd
import pyarrow.dataset as ds

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/genlib'


def _pk(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14], CalcMolFormula(m)
    except Exception:
        return '', ''


def main():
    t = ds.dataset(f'{ROOT}/data/train.parquet').to_table(
        filter=ds.field('ingest_lib') == 'enveda-np-examples', columns=['inchikey14', 'normalized_smiles']).to_pandas()
    pan = t.drop_duplicates('inchikey14').rename(columns={'inchikey14': 'key', 'normalized_smiles': 'smiles'})
    pan['set'] = 'panel'
    M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
    hb = M[M.stratum == 'np'][['key', 'truth_smiles_train']].rename(columns={'truth_smiles_train': 'smiles'})
    hb['set'] = 'hb_np'
    T = pd.concat([pan, hb], ignore_index=True)
    with Pool(14) as p:
        r = p.map(_pk, T.smiles.tolist(), chunksize=50)
    T['pik'] = [a for a, _ in r]; T['formula'] = [b for _, b in r]
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'src'])
    T['in_pool_nontrain'] = T.key.isin(set(P.key[(P.src & 2) > 0]))   # src bit 2 = COCONUT part of the pool
    T['in_pool_any'] = T.key.isin(set(P.key))
    T['in_coconut2026'] = T.key.isin(set(pd.read_parquet(
        f'{ROOT}/ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet').official_key14))
    T['in_lotus'] = T.key.isin(set(pd.read_parquet(f'{ROOT}/ext/lotus/lotus_ik14_counts.parquet').index.str[:14]))
    rows = []
    for split in ('training80', 'heldout20'):
        s = [x.strip() for x in open(f'{W}/dl/{split}.txt', encoding='utf-8', errors='replace') if x.strip()]
        with Pool(14) as p:
            r = p.map(_pk, s, chunksize=500)
        rows.append(pd.DataFrame(dict(pik=[a for a, _ in r], split=split)))
    C = pd.concat(rows); C = C[C.pik != '']
    C.to_parquet(f'{W}/tay_coconut_pik.parquet', index=False)
    T['in_tay_train80'] = T.pik.isin(set(C.pik[C.split == 'training80']))
    T['in_tay_held20'] = T.pik.isin(set(C.pik[C.split == 'heldout20']))
    T.to_parquet(f'{W}/truths.parquet', index=False)
    print(T.groupby('set')[[c for c in T.columns if c.startswith('in_')]].mean().round(3).T)
    print(T.groupby('set').size())


if __name__ == '__main__':
    main()
