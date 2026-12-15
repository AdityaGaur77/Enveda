"""CPU-only collision-energy fragmentation-path discriminator.

The score is deliberately structure/query specific: observed peaks are matched to
candidate bond-cut fragments, and high-CE matches receive credit only when a
lower-CE matched parent contains the child's atom set.  No training data or
forward model is used.
"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

ROOT = "C:/Users/adity/Downloads/Enveda"
sys.path.insert(0, ROOT + "/analysis/hardbench/vendor")
import frag_rescore as frag  # noqa: E402

TOL = 0.005
H_SHIFTS = tuple(range(-2, 4))
MAX_PEAKS = 45


def _components(n, edges, removed):
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, (a, b) in enumerate(edges):
        if i == removed:
            continue
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    out = {}
    for a in range(n):
        r = root(a)
        out[r] = out.get(r, 0) | (1 << a)
    return list(out.values()) if len(out) > 1 else []


@lru_cache(maxsize=50000)
def candidate_fragments(smiles):
    """Return (mass, atom-mask) for intact and all one-bond-cut components."""
    g = frag.mol_graph(smiles)
    if g is None:
        return None
    weights, ea, eb, _ = g
    edges = [(int(a), int(b)) for a, b in zip(ea, eb)]
    n = len(weights)
    full = (1 << n) - 1
    best = {full: 0}
    for e in range(len(edges)):
        for mask in _components(n, edges, e):
            if mask != full:
                best.setdefault(mask, 1)
    rows = []
    for mask, k in best.items():
        mass = float(sum(weights[a] for a in range(n) if (mask >> a) & 1))
        rows.append((mass, mask, k))
    rows.sort()
    return rows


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
    # Candidate-specific parent/child paths; use the strongest lower-CE support
    # for each high-CE explained peak and weight by the high-CE peak intensity.
    low_order = np.argsort(-low["it"])
    high_order = np.argsort(-high["it"])
    low_order = low_order[:MAX_PEAKS]
    high_order = high_order[:MAX_PEAKS]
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
                cmass, cmask, ck = rows[ci]
                for pi in parent_rows:
                    pmass, pmask, pk = rows[pi]
                    if pmass > cmass + 0.5 and cmask != pmask and (cmask & ~pmask) == 0:
                        # One-bond fragments are the intended evidence.  The
                        # intact parent is useful but receives less credit.
                        credit = 0.65 if pk == 0 else 1.0
                        best_parent = max(best_parent, credit * np.sqrt(low["it"][li]))
        if best_parent:
            den += np.sqrt(high["it"][hi])
            num += np.sqrt(high["it"][hi]) * best_parent
    return float(num / max(den, 1e-12)) if den else 0.0


def score_candidate(spectra, smiles):
    """Return one finite discriminator score for a candidate against query spectra."""
    return score_candidate_components(spectra, smiles)["score"]


def score_candidate_components(spectra, smiles):
    """Return CE-FPS plus its coverage/path components for ablation audits."""
    rows = candidate_fragments(smiles)
    if not rows:
        return {"score": -1.0, "coverage": -1.0, "path": -1.0, "n_specs": 0,
                "n_path_pairs": 0}
    specs = [x for x in (_spectrum(s) for s in (spectra or [])) if x is not None]
    if not specs:
        return {"score": -1.0, "coverage": -1.0, "path": -1.0, "n_specs": 0,
                "n_path_pairs": 0}
    matches = [_matches(rows, s) for s in specs]
    coverage = float(np.mean([_coverage(s, m) for s, m in zip(specs, matches)]))
    paths = []
    # Energy labels are only used within an adduct; unlabeled spectra still
    # contribute through candidate-specific explained intensity.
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
    # Coverage makes the score defined for single-CE/no-CE queries; the path
    # term is the discriminator's extra evidence when an energy ladder exists.
    return {"score": float(0.35 * coverage + 0.65 * path),
            "coverage": coverage, "path": path, "n_specs": len(specs),
            "n_path_pairs": len(paths)}


def score_row(row):
    return [score_candidate(row.get("spectra", []), c["smiles"]) for c in row["cands"]]
