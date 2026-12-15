"""R5_SWAPBENCH Q2: when all 4 neural scorers rank a same-formula challenger above the leader,
is the challenger the truth or the leader? Deployed pick per molecule (max margin44, fused, -rank),
then splits: GL-covered vs blind, ion mode, library_max bucket, agreed-margin decile.
Also the per-pair (no pick) view as a secondary.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.dirname(os.path.abspath(__file__))


def decile_labels(v):
    qs = np.quantile(v, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    return np.searchsorted(qs, v, side='right'), qs


def main():
    pairs = pd.read_parquet(os.path.join(OUT, 'pairs_npc.parquet'))
    mols = pd.read_parquet(os.path.join(OUT, 'mols_npc.parquet'))
    mols = mols[mols.eligible == True].copy()  # noqa: E712
    q = pairs[pairs.n_agree == 4].copy()
    q = q[np.isfinite(q.margin44)]
    if not len(q):
        print('no 4/4 pairs at all')
        return

    # deployed pick: per molecule max (margin44, fused, -rank)
    q = q.sort_values(['mid', 'margin44', 'fused', 'rank'], ascending=[True, False, False, True])
    pick = q.groupby('mid', as_index=False).first()
    pick = pick.merge(mols[['mid', 'has_gl', 'mode', 'lib_max', 'half', 'leader_truth']], on='mid', suffixes=('', '_mol'))
    pick['outcome'] = np.where(pick.chal_is_truth, 'chal_truth',
                               np.where(pick.leader_is_truth, 'leader_truth', 'neither'))
    d, edges = decile_labels(pick.margin44.values)
    pick['margin_dec'] = d

    def table(df, by):
        g = df.groupby(by).agg(n=('mid', 'size'), chal_truth=('chal_is_truth', 'sum'),
                               leader_truth=('leader_is_truth', 'sum'))
        g['neither'] = g.n - g.chal_truth - g.leader_truth
        g['p_chal_truth'] = (g.chal_truth / g.n).round(3)
        g['p_leader_truth'] = (g.leader_truth / g.n).round(3)
        return g

    print('=== Q2 (deployed pick, one per molecule): n =', len(pick))
    print('overall:', pick.outcome.value_counts().to_dict())
    print('\n-- covered vs blind --')
    print(table(pick, 'has_gl').to_string())
    print('\n-- ion mode --')
    print(table(pick, 'mode').to_string())
    print('\n-- library_max bucket (bench analog = max neural cosine; guard 0.825) --')
    pick['lib_bucket'] = np.where(pick.lib_max < 0.825, '<0.825', '>=0.825')
    print(table(pick, 'lib_bucket').to_string())
    print('\n-- margin decile (0 = smallest agreed margin) --')
    print(table(pick, 'margin_dec').to_string())
    print('\n-- md5 halves --')
    print(table(pick, 'half').to_string())

    print('\n=== secondary: every 4/4 pair (no pick), n =', len(q))
    qp = q.merge(mols[['mid', 'has_gl', 'mode', 'lib_max', 'half']], on='mid')
    print('chal is truth:', int(qp.chal_is_truth.sum()), '| leader is truth:', int(qp.leader_is_truth.sum()),
          '| neither:', int((~qp.chal_is_truth & ~qp.leader_is_truth).sum()))
    print('by coverage:')
    print(table(qp, 'has_gl').to_string())

    pick.to_parquet(os.path.join(OUT, 'q2_pick.parquet'))


if __name__ == '__main__':
    main()
