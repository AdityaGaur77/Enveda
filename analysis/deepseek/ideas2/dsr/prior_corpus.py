"""Corpus positional-environment counter.

For every unique structure in a corpus, decompose it into ring systems and, for each
ring atom that carries an exocyclic substituent, record

    key = (ringsytem_canonical_smiles, canonical_rank_of_ring_atom, substituent_canonical_smiles)

This is the unit that separates two positional isomers: same ring system, same
substituent multiset, different attachment rank.  Counted over a natural-product
corpus it becomes a prior on *where* nature puts substituents.

The ring-system submol deliberately drops H counts, charges and isotopes so that
two isomers share the same ring graph and therefore the same canonical ranks.
"""
import sys, os, collections
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def ring_systems(mol):
    ri = mol.GetRingInfo()
    parent = list(range(mol.GetNumAtoms()))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for ring in ri.AtomRings():
        for a in ring[1:]:
            union(ring[0], a)
    groups = collections.defaultdict(list)
    for ring in ri.AtomRings():
        groups[find(ring[0])].extend(ring)
    return [sorted(set(v)) for v in groups.values()]


def submol_of(mol, atoms):
    """Graph-only submol (no H, charge, isotope) keeping an explicit new->old map."""
    idx = {a: i for i, a in enumerate(atoms)}
    rw = Chem.RWMol()
    for a in atoms:
        at = mol.GetAtomWithIdx(a)
        na = Chem.Atom(at.GetAtomicNum())
        na.SetIsAromatic(at.GetIsAromatic())
        na.SetNoImplicit(True)
        na.SetNumExplicitHs(0)
        rw.AddAtom(na)
    for a in atoms:
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            b = nb.GetIdx()
            if b in idx and b > a:
                rw.AddBond(idx[a], idx[b], mol.GetBondBetweenAtoms(a, b).GetBondType())
    return rw.GetMol(), idx


def fragment_smiles(mol, start, exclude):
    """Canonical SMILES of the connected piece reachable from `start` without `exclude`."""
    seen = {start}
    stack = [start]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            b = nb.GetIdx()
            if b not in exclude and b not in seen:
                seen.add(b)
                stack.append(b)
    sub, _ = submol_of(mol, sorted(seen))
    s = Chem.MolToSmiles(sub)
    return s if s else '?'


def mol_keys(mol):
    """List of (ring_system_smiles, rank, substituent_smiles) triples."""
    keys = []
    for atoms in ring_systems(mol):
        if len(atoms) < 5:
            continue
        sub, _ = submol_of(mol, atoms)
        try:
            sub = Chem.Mol(sub)                     # ring perception for ranks
            ranks = list(Chem.CanonicalRankAtoms(sub, breakTies=False))
            rsmi = Chem.MolToSmiles(sub)
        except Exception:
            continue
        aset = set(atoms)
        for pos, a in enumerate(atoms):
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                b = nb.GetIdx()
                if b in aset:
                    continue
                lab = fragment_smiles(mol, b, aset)
                keys.append((rsmi, int(ranks[pos]), lab))
    return keys


def load_corpus(path, cap=None):
    """unique (inchikey14 -> smiles) from the parquet."""
    pf = pq.ParquetFile(path)
    seen = {}
    n = 0
    for batch in pf.iter_batches(columns=['inchikey14', 'normalized_smiles'], batch_size=200000):
        k = batch.column(0).to_pylist()
        s = batch.column(1).to_pylist()
        for ki, si in zip(k, s):
            n += 1
            if si and ki not in seen:
                seen[ki] = si
                if cap and len(seen) >= cap:
                    return seen
    print(f'read {n} rows -> {len(seen)} unique structures')
    return seen


if __name__ == '__main__':
    import time, pickle
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = sys.argv[2] if len(sys.argv) > 2 else 'analysis/deepseek/ideas2/dsr/work/corpus_counts.pkl'
    t0 = time.time()
    corpus = load_corpus('data/train.parquet', cap=cap or None)
    print(f'{len(corpus)} structures, {time.time()-t0:.0f}s')
    counts = collections.Counter()
    per = {}
    bad = 0
    for i, (ki, smi) in enumerate(corpus.items()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad += 1
            continue
        ks = mol_keys(m)
        per[ki] = ks
        counts.update(ks)
        if i % 20000 == 0:
            print(i, f'{time.time()-t0:.0f}s', len(counts), flush=True)
    print('bad smiles', bad, 'keys', len(counts), f'{time.time()-t0:.0f}s')
    with open(out, 'wb') as f:
        pickle.dump({'counts': counts, 'per': per}, f)
    print('wrote', out)
