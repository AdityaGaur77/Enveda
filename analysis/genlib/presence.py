"""PRESENCE TEST: are our truths in the Tay 2023 generated NP library, and how much does it grow the same-formula window?
Run: work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/genlib/presence.py
In : work/genlib/idx/sub_*.parquet (index_gen.py), work/genlib/truths.parquet (prep_truths.py), pool_meta.parquet
Out: work/genlib/gen_sub.parquet (generated rows whose formula is a truth formula, with sampling count per plain key),
     work/genlib/presence_mols.parquet, work/genlib/presence_report.json
Match = plain InChIKey14 (stereo-free first block of standard InChI) on both sides; the metric's tautomer step is checked
on the misses in a second pass (tautomer-canonical keys of the same-formula generated rows of the missed truths)."""
import glob
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/genlib'
TAU_CAP = 3000   # shortcut: tautomer keys for at most 3000 generated keys per missed formula (by sampling count)


def _pk(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]
    except Exception:
        return ''


def _tk(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi); Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
    except Exception:
        return ''


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None, p90=float(np.percentile(x, 90)) if len(x) else None)


def main():
    T = pd.read_parquet(f'{W}/truths.parquet')
    forms = set(T.formula)
    G = pd.concat([pd.read_parquet(fn) for fn in sorted(glob.glob(f'{W}/idx/sub_*.parquet'))], ignore_index=True)
    G = G[G.formula.isin(forms)]
    cnt = G.groupby('ik14').size().rename('n_sampled')
    G = G.drop_duplicates('ik14').join(cnt, on='ik14')
    print('same-formula generated rows', int(cnt.sum()), '| unique plain keys', len(G), flush=True)

    # pool plain keys for the truth formulas (dedupe generated vs pool on the same key type)
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'src'])
    Pf = P[P.formula.isin(forms)].copy()
    with Pool(14) as p:
        Pf['pik'] = p.map(_pk, Pf.smiles.tolist(), chunksize=200)
    G['in_pool'] = G.ik14.isin(set(Pf.pik)) | G.ik14.isin(set(Pf.key))
    G.to_parquet(f'{W}/gen_sub.parquet', index=False)

    gk = set(G.ik14)
    T['in_gen'] = T.pik.isin(gk) | T.key.isin(gk)
    T['gen_n_sampled'] = T.pik.map(cnt).fillna(0).astype(int)
    pool_n = Pf.groupby('formula').key.nunique()   # deploy window = whole pool (train structures + COCONUT)
    new_n = G[~G.in_pool].groupby('formula').size()
    T['win_pool'] = T.formula.map(pool_n).fillna(0).astype(int)
    T['win_added'] = T.formula.map(new_n).fillna(0).astype(int)

    # tautomer pass on the misses: canonical metric keys of same-formula generated rows
    miss = T[~T.in_gen & ~T.in_pool_nontrain]   # shortcut: tautomer pass only for pool-absent misses (the subset that adds recall)
    sub = G[G.formula.isin(set(miss.formula))].sort_values('n_sampled', ascending=False).groupby('formula').head(TAU_CAP)
    print('tautomer pass rows', len(sub), flush=True)
    with Pool(14) as p:
        tks = p.map(_tk, sub.smiles.tolist(), chunksize=50)
    tk = set(tks)
    T['in_gen_tauto'] = T.in_gen | T.key.isin(tk)
    T.to_parquet(f'{W}/presence_mols.parquet', index=False)

    rep = dict(gen_rows_same_formula=int(cnt.sum()), gen_unique_keys_same_formula=len(G), tau_cap=TAU_CAP, sets={})
    for s, g in T.groupby('set'):
        absent = ~g.in_pool_nontrain
        clean = ~g.in_tay_train80
        r = dict(n=len(g))
        for name, m in [('all', slice(None)), ('pool_absent', absent), ('not_in_tay_train80', clean),
                        ('pool_absent_and_not_train80', absent & clean), ('in_tay_held20', g.in_tay_held20)]:
            h = g[m] if not isinstance(m, slice) else g
            r[name] = dict(n=int(len(h)), in_gen=int(h.in_gen.sum()), in_gen_tauto=int(h.in_gen_tauto.sum()),
                           share=round(float(h.in_gen_tauto.mean()), 4) if len(h) else None)
        r['pool_absent_in_gen_share_of_all'] = round(float((absent & g.in_gen_tauto).mean()), 4)
        r['window_pool'] = stats(g.win_pool); r['window_pool_plus_gen'] = stats(g.win_pool + g.win_added)
        r['window_growth_factor'] = stats((g.win_pool + g.win_added) / g.win_pool.clip(lower=1))
        r['truth_gen_n_sampled_if_present'] = stats(g.gen_n_sampled[g.in_gen])
        rep['sets'][s] = r
    json.dump(rep, open(f'{W}/presence_report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
