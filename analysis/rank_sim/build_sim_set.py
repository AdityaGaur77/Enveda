"""Idea A step 2: pick the simulation molecules for the learned final ranker and write them as a notebook cell.

Sources (src column, so step 3 can weigh or drop a source):
  np   : the 250 enveda-np-examples structures (timsTOF, hidden-test pipeline). Unseen by FPNet A/B, both GLACIERs
         (ft data excluded them; MassSpecGym has no Enveda data) and the PubChem bank. Engine 2 / engine-1 ranker saw them.
  e180 : Enveda-180 structures of the GLACIER fine-tune val split (never trained on by ft2), highest NP-likeness first.
  lib  : NP-like public-library structures of the ft-data2 val split (unseen by ft2; stock GLACIER may know them).
Hide list: every train inchikey14 whose tautomer key equals a simulation key (so no tautomer twin stays in the library).

python analysis/rank_sim/build_sim_set.py  -> kaggle/nb_src/v62/c03s.py
"""
import json
import os
import zlib

import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
N_E180 = 350
OUT = f'{ROOT}/kaggle/nb_src/v62/c03s.py'


def main():
    st = pd.read_parquet(f'{ROOT}/work/cache/train_structs.parquet', columns=['inchikey14', 'smiles', 'key', 'sid'])
    by_sid = st.drop_duplicates('sid').set_index('sid')
    panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
    rows = []
    np_st = st[st.inchikey14.isin(set(panel.molecule))].drop_duplicates('inchikey14')
    for r in np_st.itertuples():
        rows.append(dict(ik=r.inchikey14, key=r.key, smiles=r.smiles, src='np'))
    it = pd.read_parquet(f'{ROOT}/work/glacier_ft_data2/train_items.parquet', columns=['sid', 'split', 'instr'])
    nps = pd.read_parquet(f'{ROOT}/work/glacier_ft_data2/np_score.parquet').drop_duplicates('sid').set_index('sid').np_score
    val = it[it.split == 'val']
    e180 = pd.Series(val[val.instr == 'TIMS'].sid.unique())
    e180 = e180[e180.isin(by_sid.index)]
    e180 = e180.iloc[(-e180.map(nps).fillna(-9)).argsort(kind='stable').values][:N_E180]
    lib = pd.Series(val[val.instr != 'TIMS'].sid.unique())
    lib = lib[lib.isin(by_sid.index)]
    for src, sids in (('e180', e180), ('lib', lib)):
        for s in sids:
            b = by_sid.loc[s]
            rows.append(dict(ik=b.inchikey14, key=b.key, smiles=b.smiles, src=src))
    sim = pd.DataFrame(rows).dropna(subset=['key'])
    sim = sim.drop_duplicates('key').drop_duplicates('ik').reset_index(drop=True)
    sim['mid'] = ['m_s' + format(zlib.crc32(k.encode()) & 0xFFFFF, '05x') for k in sim.ik]
    assert sim.mid.is_unique
    hide = sorted(set(st.inchikey14[st.key.isin(set(sim.key))]) | set(sim.ik))
    print('sim molecules', len(sim), sim.src.value_counts().to_dict(), '| hidden train inchikey14', len(hide))
    recs = [[r.mid, r.ik, r.key, r.src, r.smiles] for r in sim.itertuples()]
    src = ('# v62 SIM set (built by analysis/rank_sim/build_sim_set.py; do not edit): [mid, query inchikey14, truth key,\n'
           '# src, truth smiles] and the train inchikey14 values hidden from the library in simulation mode.\n'
           f'SIM_SET = {json.dumps(recs)}\n'
           f'SIM_HIDE = {json.dumps(hide)}\n')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w', encoding='utf-8', newline='\n').write(src)
    print('wrote', OUT, len(src) // 1024, 'KB')


if __name__ == '__main__':
    main()
