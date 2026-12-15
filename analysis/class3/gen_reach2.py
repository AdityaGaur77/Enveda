"""Class-3 generator reach v2 (2026-10-26): gen_reach.py + (a) tautomer-aware match (the metric canonicalises tautomers
before the InChIKey first block; gen_reach.py did not) and (b) new rules from work/class3/misses.csv:
chain-end homologs +-k CH2 (k 1..16, one step), aromatic F / Br, SH <-> OH, COOH <-> CONH2.

python analysis/class3/gen_reach2.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, os.path.dirname(__file__))
import gen_reach as G  # noqa: E402

RDLogger.DisableLog('rdApp.*')
_TE = rdMolStandardize.TautomerEnumerator()

NEW = {'fluoro_c': ('[c;H1:1]>>[c:1]F', dict(F=1, H=-1)),
       'bromo_c': ('[c;H1:1]>>[c:1]Br', dict(Br=1, H=-1)),
       'thiol_to_OH': ('[C:1][SH]>>[C:1]O', dict(S=-1, O=1)),
       'OH_to_thiol': ('[C:1][OH]>>[C:1]S', dict(S=1, O=-1)),
       'acid_to_amide': ('[C:1](=O)[OH]>>[C:1](=O)N', dict(N=1, H=1, O=-1)),
       'amide_to_acid': ('[C:1](=O)[NH2]>>[C:1](=O)O', dict(N=-1, H=-1, O=1))}
for k in range(1, 17):          # chain end: CH3-X -> CH3-(CH2)k-X  /  CH3-(CH2)k-X -> CH3-X (X = any non-ring atom)
    NEW[f'end_ext_{k}'] = (f'[CH3:1]-[!R:2]>>[CH3:1]{"C" * k}[*:2]', dict(C=k, H=2 * k))
    NEW[f'end_con_{k}'] = ('[CH3:1]' + '[CH2;!R]' * k + '-[!R:2]>>[CH3:1][*:2]', dict(C=-k, H=-2 * k))


def tkey(m):
    try:
        return Chem.MolToInchiKey(_TE.Canonicalize(m))[:14]
    except Exception:
        return G.ik14(m)


def reach(rel_smi, truth_key, delta):
    prods = G.D.derive(rel_smi, delta, tol=0.004, max_steps=2, max_per_analog=300)
    keys = {tkey(Chem.MolFromSmiles(p)) for p in prods + [rel_smi]}   # the parent itself counts (tautomer cases)
    return truth_key in keys, len(prods)


def run(df, tag):
    G.D._COMBOS = None; G.D._RXN.clear()
    hits, ns = [], []
    for r in df.itertuples():
        h, n = reach(r.parent, r.tk, r.delta); hits.append(h); ns.append(n)
    df[tag] = hits; df['n_' + tag] = ns


def main():
    df = pd.read_csv(f'{G.ROOT}/work/class3/misses.csv')   # one row per class-3 truth, oracle parent (miss_dump.py)
    df['tk'] = [tkey(Chem.MolFromSmiles(s)) for s in df.truth]
    df['taut_parent'] = [tkey(Chem.MolFromSmiles(p)) == t for p, t in zip(df.parent, df.tk)]
    for k, v in G.EXTRA.items():
        G.D._TRANSFORMS[k] = v
    run(df, 'old')
    G.D._TRANSFORMS.update(NEW)
    run(df, 'new')
    print('class-3 truths', len(df), '| parent is a tautomer of the truth:', int(df.taut_parent.sum()))
    print(f"reach (tautomer-aware): old rules + chain CH2 {df.old.mean():.0%} ({df.old.sum()}) | + new rules "
          f"{df.new.mean():.0%} ({df.new.sum()})")
    print(f"products per parent median: old {df.n_old.median():.0f} | new {df.n_new.median():.0f}; "
          f"p90 {df.n_old.quantile(.9):.0f} | {df.n_new.quantile(.9):.0f}")
    print(df.groupby('lib')[['old', 'new']].mean().round(2).to_string())
    print('still missed:'); print(df[~df.new].dform.value_counts().head(15).to_string())
    df.to_csv(f'{G.ROOT}/work/class3/reach2.csv', index=False)


if __name__ == '__main__':
    main()
