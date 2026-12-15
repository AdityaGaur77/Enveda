"""RDKit NP-likeness (Ertl) for the GLACIER fine-tune structures and the panel truths -> work/glacier_ft_data/np_score.parquet.

python analysis/glacier_ft/np_scores.py
"""
import os, sys, json
import numpy as np, pandas as pd
from multiprocessing import Pool

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/work/glacier_ft_data'
_M = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import RDConfig
    RDLogger.DisableLog('rdApp.*')
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
    import npscorer
    _M['np'] = npscorer
    _M['model'] = npscorer.readNPModel()


def _score(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.nan
    try:
        return float(_M['np'].scoreMol(m, _M['model']))
    except Exception:
        return np.nan


def main():
    it = pd.read_parquet(f'{D}/train_items.parquet', columns=['sid', 'smiles']).drop_duplicates('sid')
    panel = json.load(open(f'{D}/panel_eval.json'))
    smis = list(it.smiles) + [m['truth_smiles'] for m in panel]
    with Pool(7, initializer=_init) as p:
        sc = p.map(_score, smis, chunksize=500)
    n = len(it)
    out = pd.DataFrame(dict(sid=it.sid.values, np_score=sc[:n]))
    out.to_parquet(f'{D}/np_score.parquet', index=False)
    ps = np.array(sc[n:])
    print('train structures', n, 'np_score quantiles', np.nanpercentile(out.np_score, [10, 25, 50, 75, 90]).round(2))
    print('panel truths', len(ps), 'np_score quantiles', np.nanpercentile(ps, [10, 25, 50, 75, 90]).round(2))
    for t in (0.0, 0.5, 1.0):
        print(f'train share np_score > {t}:', round(float((out.np_score > t).mean()), 3), '| panel', round(float((ps > t).mean()), 3))


if __name__ == '__main__':
    main()
