"""graft: data-driven class-3 generator = swap ONE substituent of a parent for a substituent seen in natural products.

parent P, target mass M  ->  for every cut site of P (each acyclic single bond in both directions, and each atom that
carries an H) remove the old group R1 and attach a group R2 from the substituent library (build_sublib.py) with
mass(R2) = mass(R1) + (M - mass(P)), seen >= cmin times on the same kind of atom (context). R2 may be H (= removal).

Score of a product = log10 of the library count of (R2, context): frequent natural-product decorations first.
This covers the hand-written derive() rules of one step (hydroxyl, methyl, acetyl, sugars, acyls ...) and thousands of
groups they lack (tigloyl, angeloyl, isovaleryl, disaccharides, acyl sugars, long chains ...), in ONE step.
"""
import numpy as np
import pandas as pd

H_MASS = 1.00782503
MAXH = 24
H_COUNT = 1e6        # library "count" of a plain H at any site (removal of a group is always chemically possible)


def ctx_of(a):
    return a.GetSymbol() + ('a' if a.GetIsAromatic() else ('r' if a.IsInRing() else 'c'))


class SubLib:
    def __init__(self, path, cmin=3):
        D = pd.read_parquet(path)
        D = D[D.n >= cmin]
        self.by = {}
        for ctx, g in D.groupby('ctx'):
            g = g.sort_values('mass')
            self.by[ctx] = (g.mass.values, g['sub'].values, g.n.values)
        self.cnt = dict(zip(zip(D['sub'], D.ctx), D.n))
        self._mol = {}

    def query(self, ctx, mass, tol, top):
        if ctx not in self.by:
            return []
        ms, ss, ns = self.by[ctx]
        lo, hi = np.searchsorted(ms, [mass - tol, mass + tol])
        if hi <= lo:
            return []
        o = np.argsort(-ns[lo:hi])[:top] + lo
        return [(ss[k], int(ns[k])) for k in o]

    def mol(self, sub):
        from rdkit import Chem
        m = self._mol.get(sub)
        if m is None:
            m = Chem.MolFromSmiles(sub)
            for a in m.GetAtoms():
                if a.GetAtomicNum() == 0:
                    a.SetAtomMapNum(1)
            self._mol[sub] = m
        return m


def _piece_mass(piece):
    from rdkit.Chem.Descriptors import ExactMolWt
    return ExactMolWt(piece)          # the dummy atom weighs 0


_BAD = []


def _odd(m):
    """True for products that natural products almost never show (geminal diol, peroxide, O-N, O-halogen)."""
    from rdkit import Chem
    if not _BAD:
        _BAD.extend(Chem.MolFromSmarts(x) for x in ('[CX4]([OX2H])[OX2H]', '[OX2][OX2]', '[OX2][NX3]', '[OX2][F,Cl,Br,I]',
                                                    '[NX3][NX3]', '[SX2][OX2]'))
    return any(m.HasSubstructMatch(p) for p in _BAD)


def _join(core, r2):
    """core and r2 each hold one dummy with atom map 1 -> joined, sanitized canonical SMILES (or None)."""
    from rdkit import Chem
    try:
        m = Chem.molzip(core, r2)
        Chem.SanitizeMol(m)
        if _odd(m):
            return None
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def _cap_h(core):
    """Replace the dummy of `core` by H."""
    from rdkit import Chem
    try:
        rw = Chem.RWMol(core)
        d = next(a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0)
        nb = rw.GetAtomWithIdx(d).GetNeighbors()[0]
        if nb.GetIsAromatic() and nb.GetAtomicNum() != 6:
            nb.SetNumExplicitHs(nb.GetNumExplicitHs() + 1)
        rw.RemoveAtom(d)
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def _h_core(m, i):
    """Copy of m with one H of atom i replaced by a dummy (atom map 1); None if not possible."""
    from rdkit import Chem
    rw = Chem.RWMol(m)
    a = rw.GetAtomWithIdx(i)
    if a.GetNumExplicitHs() > 0:
        a.SetNumExplicitHs(a.GetNumExplicitHs() - 1)
    d = rw.AddAtom(Chem.Atom(0))
    rw.GetAtomWithIdx(d).SetAtomMapNum(1)
    rw.AddBond(i, d, Chem.BondType.SINGLE)
    try:
        mm = rw.GetMol()
        Chem.SanitizeMol(mm)
        return mm
    except Exception:
        return None


def graft(smiles, delta, lib, tol=0.003, top_per_site=6, max_products=300, max_r1=MAXH, min_core=4):
    """Return [(product SMILES, score, edit)] sorted by score (best first). edit = 'R1>>R2@ctx'."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    Chem.RemoveStereochemistry(m)
    self_smi = Chem.MolToSmiles(m)
    out = {}

    def add(smi, score, edit):
        if smi is None or smi == self_smi:
            return
        if smi not in out or out[smi][0] < score:
            out[smi] = (score, edit)

    # (a) H sites: one atom per symmetry class
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    seen = set()
    for a in m.GetAtoms():
        if a.GetTotalNumHs() == 0 or ranks[a.GetIdx()] in seen:
            continue
        seen.add(ranks[a.GetIdx()])
        ctx = ctx_of(a)
        cands = lib.query(ctx, H_MASS + delta, tol, top_per_site)
        if not cands:
            continue
        core = _h_core(m, a.GetIdx())
        if core is None:
            continue
        for sub, n in cands:
            add(_join(core, lib.mol(sub)), np.log10(n), f'H>>{sub}@{ctx}')
    # (b) acyclic single bonds, both directions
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
        for core, r1, catom in ((frs[ia], frs[1 - ia], i), (frs[1 - ia], frs[ia], j)):
            if r1.GetNumHeavyAtoms() > max_r1 or core.GetNumHeavyAtoms() < min_core:
                continue
            ctx = ctx_of(m.GetAtomWithIdx(catom))
            want = _piece_mass(r1) + delta
            r1s = Chem.MolToSmiles(r1)
            core = Chem.Mol(core)
            for a in core.GetAtoms():
                if a.GetAtomicNum() == 0:
                    a.SetAtomMapNum(1)
            if abs(want - H_MASS) <= tol:
                add(_cap_h(core), np.log10(H_COUNT), f'{r1s}>>H@{ctx}')
            if want < 10:
                continue
            for sub, n in lib.query(ctx, want, tol, top_per_site):
                if sub == r1s:
                    continue
                add(_join(core, lib.mol(sub)), np.log10(n), f'{r1s}>>{sub}@{ctx}')
    res = sorted(((s, v[0], v[1]) for s, v in out.items()), key=lambda x: -x[1])
    return res[:max_products]


def graft_iso(smiles, lib, max_products=300, max_r1=MAXH, min_core=4):
    """Same-formula isomers of a parent: MOVE one substituent R1 to another atom that carries an H and where the
    library has seen R1 on that kind of atom. Return [(product SMILES, score, edit)], best first."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    Chem.RemoveStereochemistry(m)
    self_smi = Chem.MolToSmiles(m)
    out = {}
    done = set()
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        i = b.GetBeginAtomIdx()
        fm = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
        amap = []
        try:
            frs = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=amap)
        except Exception:
            continue
        if len(frs) != 2:
            continue
        ia = 0 if i in amap[0] else 1
        for core, r1 in ((frs[ia], frs[1 - ia]), (frs[1 - ia], frs[ia])):
            if r1.GetNumHeavyAtoms() > max_r1 or core.GetNumHeavyAtoms() < min_core:
                continue
            r1s = Chem.MolToSmiles(r1)
            base_smi = _cap_h(core)
            if base_smi is None or (base_smi, r1s) in done:
                continue
            done.add((base_smi, r1s))
            base = Chem.MolFromSmiles(base_smi)
            if base is None:
                continue
            r1m = lib.mol(r1s)
            ranks = list(Chem.CanonicalRankAtoms(base, breakTies=False))
            seen = set()
            for a in base.GetAtoms():
                if a.GetTotalNumHs() == 0 or ranks[a.GetIdx()] in seen:
                    continue
                seen.add(ranks[a.GetIdx()])
                ctx = ctx_of(a)
                n = lib.cnt.get((r1s, ctx), 0)
                if n <= 0:
                    continue
                c2 = _h_core(base, a.GetIdx())
                if c2 is None:
                    continue
                smi = _join(c2, r1m)
                if smi is None or smi == self_smi:
                    continue
                sc = float(np.log10(n))
                if smi not in out or out[smi][0] < sc:
                    out[smi] = (sc, f'move {r1s}@{ctx}')
    res = sorted(((s, v[0], v[1]) for s, v in out.items()), key=lambda x: -x[1])
    return res[:max_products]
