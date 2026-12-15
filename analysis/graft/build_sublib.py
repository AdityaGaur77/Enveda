"""graft step 1: substituent library mined from the natural-product pool (data-driven edit vocabulary).

Every acyclic single bond between heavy atoms of every pool NP (src 2 = COCONUT, 3 = other NP sources; stereo removed)
is cut once. Each side with <= MAXH heavy atoms is recorded as a substituent "*-R" together with the context of the atom
it was attached to (element + a = aromatic, r = ring, c = chain). Count = number of molecules that show (R, context).

Output work/graft/sublib.parquet: sub (SMILES with *), ctx, n (molecule count), mass (exact mass of R without *),
nh (heavy atoms), formula.

fiora_venv python -I -X utf8 analysis/graft/build_sublib.py [--procs 5] [--n 0]
"""
import argparse
import os
import time
from collections import Counter
from multiprocessing import Pool

import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/graft'
MAXH = 24


def ctx_of(a):
    return a.GetSymbol() + ('a' if a.GetIsAromatic() else ('r' if a.IsInRing() else 'c'))


def cut_pieces(m):
    """Yield (bond idx, atom idx A, atom idx B, piece mol holding A, piece mol holding B) for each acyclic single bond."""
    from rdkit import Chem
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
        amap = []
        try:
            frs = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=amap)
        except Exception:
            continue
        if len(frs) != 2:
            continue
        ia = 0 if i in amap[0] else 1
        yield b.GetIdx(), i, j, frs[ia], frs[1 - ia]


def work(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    c = Counter()
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        seen = set()
        for _, i, j, pa, pb in cut_pieces(m):
            for piece, other in ((pa, j), (pb, i)):
                if piece.GetNumHeavyAtoms() > MAXH:      # the dummy has atomic number 0 -> not counted
                    continue
                seen.add((Chem.MolToSmiles(piece), ctx_of(m.GetAtomWithIdx(other))))
        c.update(seen)
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=5); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    P = pd.read_parquet(f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['smiles', 'src'])
    S = P[P.src >= 2].smiles.tolist()
    if a.n:
        S = S[::max(1, len(S) // a.n)]
    chunks = [S[i:i + 1000] for i in range(0, len(S), 1000)]
    t0 = time.time(); C = Counter()
    with Pool(a.procs) as pool:
        for k, c in enumerate(pool.imap_unordered(work, chunks)):
            C.update(c)
            if (k + 1) % 50 == 0:
                print(f'{k + 1}/{len(chunks)} chunks {time.time() - t0:.0f}s unique {len(C)}', flush=True)
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    D = pd.DataFrame([(s, x, n) for (s, x), n in C.items() if n >= 2], columns=['sub', 'ctx', 'n'])
    meta = {}
    for sub in D['sub'].unique():
        m = Chem.MolFromSmiles(sub)
        meta[sub] = (ExactMolWt(m), m.GetNumHeavyAtoms(), CalcMolFormula(m).replace('*', ''))   # dummy mass = 0
    D['mass'] = [meta[s][0] for s in D['sub']]; D['nh'] = [meta[s][1] for s in D['sub']]
    D['formula'] = [meta[s][2] for s in D['sub']]
    D = D.sort_values('mass').reset_index(drop=True)
    D.to_parquet(f'{OUT}/sublib{a.tag}.parquet')
    print('molecules', len(S), 'rows (n>=2)', len(D), 'unique subs', D['sub'].nunique(), f'{time.time() - t0:.0f}s')
    print(D.sort_values('n', ascending=False).head(30).to_string())


if __name__ == '__main__':
    main()
