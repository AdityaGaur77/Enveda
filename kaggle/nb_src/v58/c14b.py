# v45: same-formula isomer re-scoring with GLOBAL scales (CFG['FUSE_MODE'] == 'global').
# The public fusion z-scores the ranker score and every forward-model score inside each formula group. In a 2-member
# group every z is +-0.71 whatever the real gap, so a near-tie in ICEBERG can overturn a clear ranker lead. Here each
# column is centred inside the group but divided by ONE scale per column: the median within-group std of that column
# over all groups of the same step (all molecules). Big gaps stay big, tiny gaps stay tiny. Missing values -> 0.
import math as _m


def _gl_get(smis, keys, sc):
    if isinstance(sc, dict):
        def of(i):
            v = sc.get(smis[i])
            if v is None and keys is not None:
                v = sc.get(keys[i])
            return v
    else:
        def of(i):
            return sc[i] if sc is not None and i < len(sc) else None
    return of


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if _m.isfinite(v) else None


def fuse_groups(smis, keys, scores, forms, dicts, top_n, min_covered=2):
    """[(idx, cols)] for every formula group (>= 2 members inside top_n) where at least one re-scorer covers
    >= min_covered members; cols[0] = ranker scores, cols[1:] = one value list per re-scorer (None = missing)."""
    m = min(int(top_n), len(smis))
    groups = {}
    for i in range(m):
        groups.setdefault(forms[i], []).append(i)
    gets = [_gl_get(smis, keys, d) if d else None for d in dicts]
    out = []
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = [[_num(scores[i]) for i in idx]]
        for g in gets:
            cols.append([_num(g(i)) for i in idx] if g else [None] * len(idx))
        if not any(sum(v is not None for v in c) >= max(2, min_covered) for c in cols[1:]):
            continue
        out.append((idx, cols))
    return out


def _sd(vals):
    xs = [v for v in vals if v is not None]
    if len(xs) < 2:
        return None
    mu = sum(xs) / len(xs)
    sd = _m.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    return sd if sd > 0 else None


def fit_scales(entries):
    """entries: [(smis, keys, scores, forms, dicts, top_n)] of one step. Returns one scale per column
    (median within-group std over all eligible groups)."""
    per = None
    for e in entries:
        for idx, cols in fuse_groups(*e):
            if per is None:
                per = [[] for _ in cols]
            for c, col in enumerate(cols):
                s = _sd(col)
                if s is not None:
                    per[c].append(s)
    if per is None:
        return None
    return [sorted(p)[len(p) // 2] if p else 1.0 for p in per]


def rerank_global(smis, keys, scores, forms, dicts, lams, top_n, scales):
    """Like gl_fuse.rerank_multi, but each column is centred in the group and divided by its global scale."""
    order = list(range(len(smis)))
    if not scales:
        return order
    for idx, cols in fuse_groups(smis, keys, scores, forms, dicts, top_n):
        fused = [0.0] * len(idx)
        for c, col in enumerate(cols):
            xs = [v for v in col if v is not None]
            if len(xs) < 2:
                continue
            mu = sum(xs) / len(xs)
            w = 1.0 if c == 0 else float(lams[c - 1])
            for k, v in enumerate(col):
                if v is not None:
                    fused[k] += w * (v - mu) / scales[c]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-round(fused[k] / 1e-9), k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


FUSE_MODE = CFG['FUSE_MODE']
print('v45 isomer re-scoring fusion mode:', FUSE_MODE)
