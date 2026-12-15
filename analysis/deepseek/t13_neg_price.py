"""T13_NEG step 2: run cell-41 arm-a exactly on the 11 r5 negative-mode-only lists; try cheap variants.

Region = r5 clean lists whose spectra are all negative polarity (no [M+H]+, ICE/GL cannot score).
Two base orders: san (sanpier stand-in, primary in n1_leakfree) and nnpop (neural z + .25 z(pop)).
No writes outside analysis/deepseek/work.
"""
import sys, json, itertools
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n

W = ROOT / "analysis/deepseek/work"
c41 = n.load_c41()
Qs, spectra = n.load_lists(c41, "san")
n.prepare_votes(Qs, c41)
Qp, _ = n.load_lists(c41, "nnpop")
n.prepare_votes(Qp, c41)

NEG = sorted(qk for qk, g in spectra.items()
             if all(str(p).strip().lower()[:1] in ("n", "-") for p in g.pol.astype(str)))
print("neg-only", len(NEG), NEG)

MODELS = n.MODELS
formula, key = c41["_c2_chem"]()
Z = c41["_c2_z"]
BAD = set(("", "C", "CC", "CCC"))


def rank_after(d, rank, order_second=False):
    """rank = 1-based position of the challenger to promote to rank 1."""
    L = list(d["S"])
    j = rank - 1
    chal = L[j]
    return [chal, L[0]] + [s for s in L[1:] if s != chal]


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def analyse(d, votes_min=4, formula_req=True, ranks=None, allow_bad=False):
    """Return (chosen_rank, info) for a neg-only list, cell-41 arm-a style but parameterised."""
    L = list(dict.fromkeys(d["S"][:25]))
    if len(L) < 2:
        return None, dict(stage="short")
    lead = L[0]
    if lead in BAD and not allow_bad:
        return None, dict(stage="bad_lead")
    N4 = [d["raw"][m] for m in MODELS]
    rl = [float(N4[k].get(lead, np.nan)) for k in range(4)]
    if not all(np.isfinite(x) for x in rl):
        return None, dict(stage="lead_unscored")
    zz = [Z(L, d["raw"][m]) for m in MODELS]
    fl = formula(lead)
    positions = ranks if ranks is not None else range(1, len(L))
    cands = []
    for j in positions:
        c = L[j]
        if c in BAD and not allow_bad:
            continue
        if formula_req and not (fl and formula(c) == fl):
            continue
        rc = [float(N4[k].get(c, np.nan)) for k in range(4)]
        if not all(np.isfinite(x) for x in rc):
            continue
        votes = sum(x > y for x, y in zip(rc, rl))
        if votes < votes_min:
            continue
        agreed = min(z[c] - z[lead] for z in zz)
        if not np.isfinite(agreed):
            continue
        cands.append((agreed, j, c, votes))
    if not cands:
        return None, dict(stage="no_candidate")
    cands.sort(key=lambda t: (-t[0], -t[1]))
    kl = key(lead)
    for agreed, j, c, votes in cands:
        kc = key(c)
        if kc is not None and kc != kl:
            return j + 1, dict(stage="fire", chal=c, agreed=round(float(agreed), 4), votes=votes,
                               rank=len(L), n_cand=len(cands))
    return None, dict(stage="same_key_only")


def price(name, base_rows, picks, region_qk, rng, draws=2000, ranks_pool=None):
    """picks: qk -> challenger rank. Region: all neg-only qks (control draws from them)."""
    by = {d["qk"]: d for d in base_rows}
    deltas = {}
    for qk, r in picks.items():
        d = by[qk]
        before = rr(d["t"])
        tk = d["keys"][d["t"] - 1] if d["t"] else None
        L1 = rank_after(d, r)
        after = rr(L1.index(next(s for s, k in zip(d["S"], d["keys"]) if k == tk)) + 1) if tk else 0.0
        deltas[qk] = after - before
    units = sum(deltas.values())
    half0 = sum(v for qk, v in deltas.items() if by[qk]["h"] == 0)
    half1 = sum(v for qk, v in deltas.items() if by[qk]["h"] == 1)
    # null: same ranks on random region lists (no list twice), challenger random at same rank
    null = []
    ranks = [picks[q] for q in picks]
    qks = list(region_qk)
    for _ in range(draws):
        if len(ranks) > len(qks):
            break
        sel = rng.choice(len(qks), size=len(ranks), replace=False)
        tot = 0.0
        for si, r in zip(sel, ranks):
            d = by[qks[si]]
            if len(d["S"]) < r:
                continue
            tk = d["keys"][d["t"] - 1] if d["t"] else None
            L1 = rank_after(d, r)
            after = rr(L1.index(next(s for s, k in zip(d["S"], d["keys"]) if k == tk)) + 1) if tk else 0.0
            tot += after - rr(d["t"])
        null.append(tot)
    null = np.asarray(null)
    return dict(name=name, fires=len(picks), fix=int(sum(v > 1e-12 for v in deltas.values())),
                hurt=int(sum(v < -1e-12 for v in deltas.values())),
                neutral=int(sum(abs(v) <= 1e-12 for v in deltas.values())),
                units=round(units, 4), half0=round(half0, 4), half1=round(half1, 4),
                jitter_mean=round(float(null.mean()), 4), jitter_p95=round(float(np.quantile(null, .95)), 4),
                p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 4),
                rows={qk: dict(rank=int(r), delta=round(deltas[qk], 4), t=by[qk]["t"], h=by[qk]["h"]) for qk, r in picks.items()})


def run(order_name, Q):
    by = {d["qk"]: d for d in Q}
    print("\n=====", order_name)
    for qk in NEG:
        d = by[qk]
        r, info = analyse(d)
        print(f"  {qk} t={d['t']:3d} h={d['h']} n={len(d['S']):2d} votes2={d.get('votes')} "
              f"found={r} {info}")
    variants = {
        "arm-a 4/4 formula (cell rule)": dict(votes_min=4, formula_req=True, ranks=None),
        "arm-a 3/4 formula": dict(votes_min=3, formula_req=True, ranks=None),
        "rank-2 only 4/4 no formula": dict(votes_min=4, formula_req=False, ranks=[1]),
        "rank-2 only 4/4 same formula": dict(votes_min=4, formula_req=True, ranks=[1]),
        "rank-2 only 3/4 no formula": dict(votes_min=3, formula_req=False, ranks=[1]),
        "top-5 ranks only 4/4 formula": dict(votes_min=4, formula_req=True, ranks=range(1, 5)),
        "any-cand 3/4 no formula": dict(votes_min=3, formula_req=False, ranks=None),
    }
    out = []
    for name, kw in variants.items():
        picks = {}
        for qk in NEG:
            r, info = analyse(by[qk], **kw)
            if r:
                picks[qk] = r
        rng = np.random.default_rng(1313)
        out.append(price(name, Q, picks, NEG, rng))
    for r in out:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1",
                                  "jitter_p95", "jitter_mean", "p_ge")})
        print("   ", r["rows"])
    return out


res = {}
res["san"] = run("san order", Qs)
res["nnpop"] = run("nnpop order", Qp)
(W / "t13_neg_price.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf8")
print("\nwrote", W / "t13_neg_price.json")
