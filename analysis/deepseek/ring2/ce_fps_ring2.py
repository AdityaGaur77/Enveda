"""CE-FPS with ring-opening two-bond cuts.

This is a copy of `analysis/outside/codex3/cascade_discriminator.py` with the
fragment enumerator extended.  Everything else (peak matching, coverage,
energy-ladder parent/child path term, score weights 0.35/0.65, H shifts
-2..+3, 45 peaks, 0.005 Da) is byte-for-byte the same behaviour.

Why ring-selective two-bond cuts: a bond in a ring cannot separate the graph
when it is the only bond removed, so one-bond CE-FPS is blind to ring size,
ring count and ring opening.  The extra fragments are the connected pieces
left after removing

  * two bonds that belong to the same SSSR ring   (opens that ring), or
  * one ring bond plus one exocyclic bond          (ring atom - non-ring atom).

Any other bond pair is not enumerated.  Fragments are deduplicated by atom
mask and capped per candidate at FRAG_CAP (intact and one-bond fragments are
always kept; ring-pair fragments are kept in enumeration order up to the
cap).  `FragMeta.capped` counts the ring-pair fragments dropped.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from itertools import combinations

import numpy as np
from rdkit import Chem, RDLogger

ROOT = "C:/Users/adity/Downloads/Enveda"
sys.path.insert(0, ROOT + "/analysis/hardbench/vendor")
import frag_rescore as frag  # noqa: E402

RDLogger.DisableLog("rdApp.*")

TOL = 0.005
H_SHIFTS = tuple(range(-2, 4))
MAX_PEAKS = 45
FRAG_CAP = 4096


def _mol(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        m = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if m is None or m.GetNumAtoms() == 0:
        return None
    return m


def _components(n, edges, removed):
    """Connected components after deleting the bond indices in `removed`."""
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, (a, b) in enumerate(edges):
        if i in removed:
            continue
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    out = {}
    for a in range(n):
        r = root(a)
        out[r] = out.get(r, 0) | (1 << a)
    return list(out.values()) if len(out) > 1 else []


def _ring_pairs(mol, nb):
    """Bond-index pairs: same-ring pairs plus ring-bond/exocyclic pairs."""
    ring_bond = np.zeros(nb, bool)
    for b in mol.GetBonds():
        ring_bond[b.GetIdx()] = b.IsInRing()

    same = set()
    for atoms in mol.GetRingInfo().AtomRings():
        bs = []
        for k in range(len(atoms)):
            a, b = atoms[k], atoms[(k + 1) % len(atoms)]
            bd = mol.GetBondBetweenAtoms(a, b)
            if bd is not None:
                bs.append(bd.GetIdx())
        for i, j in combinations(bs, 2):
            same.add((i, j) if i < j else (j, i))

    exo = []
    for b in mol.GetBonds():
        if b.IsInRing():
            continue
        r1 = b.GetBeginAtom().IsInRing()
        r2 = b.GetEndAtom().IsInRing()
        if r1 != r2:  # exactly one endpoint on a ring
            exo.append(b.GetIdx())

    pairs = set(same)
    for i in np.flatnonzero(ring_bond):
        i = int(i)
        for j in exo:
            pairs.add((i, j) if i < j else (j, i))
    return sorted(pairs)


@lru_cache(maxsize=50000)
def candidate_fragments(smiles):
    """(rows, meta): rows are (neutral mass, atom mask, cleavages), meta counts."""
    mol = _mol(smiles)
    if mol is None:
        return None
    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    weights = np.empty(n, np.float64)
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        am = frag.AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        weights[a.GetIdx()] = am + a.GetTotalNumHs() * frag.H
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = len(edges)
    full = (1 << n) - 1

    best = {full: 0}
    for e in range(nb):
        for mask in _components(n, edges, (e,)):
            if mask != full:
                best.setdefault(mask, 1)
    pairs = _ring_pairs(mol, nb)
    for e, f in pairs:
        for mask in _components(n, edges, (e, f)):
            if mask != full:
                best.setdefault(mask, 2)

    items = list(best.items())
    n_k2_all = sum(1 for _, k in items if k == 2)
    capped = 0
    if len(items) > FRAG_CAP:
        base = [(m, k) for m, k in items if k != 2]
        two = [(m, k) for m, k in items if k == 2]
        room = max(0, FRAG_CAP - len(base))
        capped = max(0, len(two) - room)
        items = base + two[:room]

    rows = []
    for mask, k in items:
        mass = float(sum(weights[a] for a in range(n) if (mask >> a) & 1))
        rows.append((mass, mask, k))
    rows.sort()
    meta = {"n_frags": len(rows), "n_frags_k2": n_k2_all, "capped": capped,
            "n_atoms": n, "n_ring_pairs": len(pairs)}
    return rows, meta


def _spectrum(s):
    mz = np.asarray(s.get("mz", ()), dtype=float).ravel()
    it = np.asarray(s.get("it", ()), dtype=float).ravel()
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    order = np.argsort(-it, kind="stable")[:MAX_PEAKS]
    mz, it = mz[order], it[order]
    it = it / max(float(it.max()), 1e-12)
    carriers = frag._carriers(s.get("adduct"), s.get("mode"))
    shifts = np.asarray([c + dh * frag.H for c in carriers for dh in H_SHIFTS], dtype=float)
    ce = s.get("ce_ev", ())
    ce_arr = np.asarray(ce, dtype=float).ravel() if ce is not None else np.zeros(0)
    ce_arr = ce_arr[np.isfinite(ce_arr)]
    ce = float(np.mean(ce_arr)) if len(ce_arr) else None
    return {"mz": mz, "it": it, "shifts": shifts, "ce": ce,
            "adduct": str(s.get("adduct") or "")}


def _matches(rows, sp):
    """Per peak, all fragment row indices within tolerance."""
    masses = np.asarray([r[0] for r in rows], dtype=float)
    out = []
    for mz in sp["mz"]:
        q = mz - sp["shifts"]
        hits = set()
        for x in q:
            lo = int(np.searchsorted(masses, x - TOL, side="left"))
            hi = int(np.searchsorted(masses, x + TOL, side="right"))
            hits.update(range(lo, hi))
        out.append(tuple(hits))
    return out


def _coverage(sp, matches):
    w = np.sqrt(sp["it"])
    return float(np.sum(w * np.array([bool(x) for x in matches])) / max(float(w.sum()), 1e-12))


def _path_score(low, high, mlow, mhigh, rows):
    """Connectivity-aware parent support from a lower to a higher CE spectrum."""
    low_order = np.argsort(-low["it"])[:MAX_PEAKS]
    high_order = np.argsort(-high["it"])[:MAX_PEAKS]
    num = den = 0.0
    for hi in high_order:
        child_rows = mhigh[hi]
        if not child_rows:
            continue
        best_parent = 0.0
        for li in low_order:
            if low["mz"][li] <= high["mz"][hi] + 0.5:
                continue
            parent_rows = mlow[li]
            if not parent_rows:
                continue
            for ci in child_rows:
                cmass, cmask, _ = rows[ci]
                for pi in parent_rows:
                    pmass, pmask, pk = rows[pi]
                    if pmass > cmass + 0.5 and cmask != pmask and (cmask & ~pmask) == 0:
                        credit = 0.65 if pk == 0 else 1.0
                        best_parent = max(best_parent, credit * np.sqrt(low["it"][li]))
        if best_parent:
            den += np.sqrt(high["it"][hi])
            num += np.sqrt(high["it"][hi]) * best_parent
    return float(num / max(den, 1e-12)) if den else 0.0


def score_candidate(spectra, smiles):
    return score_candidate_components(spectra, smiles)["score"]


def score_candidate_components(spectra, smiles):
    got = candidate_fragments(smiles)
    if not got:
        return {"score": -1.0, "coverage": -1.0, "path": -1.0, "n_specs": 0,
                "n_path_pairs": 0, "n_frags": 0, "n_frags_k2": 0, "capped": 0,
                "n_atoms": 0, "n_ring_pairs": 0}
    rows, meta = got
    specs = [x for x in (_spectrum(s) for s in (spectra or [])) if x is not None]
    if not specs:
        return {"score": -1.0, "coverage": -1.0, "path": -1.0, "n_specs": 0,
                "n_path_pairs": 0, **meta}
    matches = [_matches(rows, s) for s in specs]
    coverage = float(np.mean([_coverage(s, m) for s, m in zip(specs, matches)]))
    paths = []
    by_adduct = {}
    for i, s in enumerate(specs):
        if s["ce"] is not None:
            by_adduct.setdefault(s["adduct"], []).append(i)
    for inds in by_adduct.values():
        inds.sort(key=lambda i: specs[i]["ce"])
        for a, b in zip(inds, inds[1:]):
            if specs[b]["ce"] > specs[a]["ce"]:
                paths.append(_path_score(specs[a], specs[b], matches[a], matches[b], rows))
    path = float(np.mean(paths)) if paths else 0.0
    return {"score": float(0.35 * coverage + 0.65 * path),
            "coverage": coverage, "path": path, "n_specs": len(specs),
            "n_path_pairs": len(paths), **meta}


def score_row(row):
    return [score_candidate(row.get("spectra", []), c["smiles"]) for c in row["cands"]]
