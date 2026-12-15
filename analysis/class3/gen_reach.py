"""Class-3 generator reach (2026-10-25): for bench truths missing from the PubChem tier, start from their nearest OTHER
training structure (oracle analog = best case) and run engine 1's derive() (v4b casmi/derive.py, max 2 steps,
mass-matched) -> is the truth among the products? Then the same with two extra transforms that the rule set lacks:
aliphatic chain extension (insert CH2 into a non-ring C-C bond) and contraction (remove a non-ring CH2 between carbons).
Also reports the product count (how many same-mass isomers the ranking would have to beat).

python analysis/class3/gen_reach.py
"""
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import inchi, rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
ROOT = r'C:/Users/adity/Downloads/Enveda'
sys.path.insert(0, f'{ROOT}/ext/ahmedberatozer__casmi26-v4b-models/code')
from casmi import derive as D  # noqa: E402

EXTRA = {'chain_ext_CH2': ('[C;!R;!$(C=*):1]-[C;!R;!$(C=*):2]>>[C:1]C[C:2]', dict(C=1, H=2)),
         'chain_con_CH2': ('[C;!R:1][CH2;!R][C;!R:2]>>[C:1][C:2]', dict(C=-1, H=-2))}


def ik14(m):
    try:
        return inchi.MolToInchiKey(m)[:14]
    except Exception:
        return None


def reach(rel_smi, truth_key, delta):
    prods = D.derive(rel_smi, delta, tol=0.004, max_steps=2, max_per_analog=300)
    keys = {ik14(Chem.MolFromSmiles(p)) for p in prods}
    return truth_key in keys, len(prods)


def main():
    b = json.load(open(f'{ROOT}/work/isobench/bench.json'))
    miss = [m for m in b if not np.isfinite(next(c['pop'] for c in m['cands'] if c['truth']))]
    st = pd.read_parquet(f'{ROOT}/work/cache/train_structs.parquet', columns=['inchikey14', 'smiles'])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [(k, s, Chem.MolFromSmiles(s)) for k, s in zip(st.inchikey14, st.smiles)]
    mols = [x for x in mols if x[2] is not None]
    fps = [gen.GetFingerprint(x[2]) for x in mols]; keys = np.array([x[0] for x in mols])
    rel_of = {}
    for m in miss:
        mt = Chem.MolFromSmiles(m['truth_smiles'])
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mt), fps)); sims[keys == m['key']] = -1
        j = int(np.argmax(sims))
        rel_of[m['mid']] = (mols[j][1], float(sims[j]), ExactMolWt(mt) - ExactMolWt(mols[j][2]))
    rows = []
    for m in miss:
        rs, sim, delta = rel_of[m['mid']]
        r0, n0 = reach(rs, m['key'], delta)
        rows.append(dict(lib=m['lib'], sim=sim, base=r0, n_base=n0))
    for k, v in EXTRA.items():                       # add the two chain transforms to the rule set
        D._TRANSFORMS[k] = v
    D._COMBOS = None; D._RXN.clear()
    for i, m in enumerate(miss):
        rs, sim, delta = rel_of[m['mid']]
        r1, n1 = reach(rs, m['key'], delta)
        rows[i].update(ext=r1, n_ext=n1)
    df = pd.DataFrame(rows)
    print('class-3 bench truths', len(df), '| oracle nearest relative Tanimoto median', round(df.sim.median(), 2))
    print(f"generator reach (truth produced): current rules {df.base.mean():.0%} ({df.base.sum()}) | "
          f"+ chain CH2 rules {df.ext.mean():.0%} ({df.ext.sum()})")
    print(f"products per parent: current median {df.n_base.median():.0f} | + chain rules median {df.n_ext.median():.0f}")
    print(df.groupby('lib')[['base', 'ext']].mean().round(2).to_string())


if __name__ == '__main__':
    main()
