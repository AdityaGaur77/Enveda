"""AN-SELF2 arm definitions, shared by the scoring pass and the evaluator.

Anchor sources:
  train          - the 5 deployed train anchors (an_slots_nb_warm.parquet)
  train+pseudo   - + up to 5 pseudo anchors from other bench queries (label = their shipped rank-1)
  pseudo         - pseudo anchors only (diagnostic)
  train+oracle   - + the neighbour's true structure (oracle, unshippable upper bound)
  oracle         - oracle anchors only (diagnostic)

Aggregation: max (shipped cell) or sum (the task's literal vote; an_self secondary result).
Label rule: allow (deployable) or strict (drop a pseudo edge whose label is the target's own
metric truth; bench-only, reported to bound inflation).
Gate (fitted on the fit half only):
  none
  agree >= x        tan(target base rank-1, pseudo label)          per edge
  nb_margin >= q    neighbour's base fused-score margin            per edge
  nb_top1cos >= x   neighbour's strongest train-anchor cosine      per edge
  t_margin >= q     target's own base fused-score margin           per target
"""

POSITIONS = (2, 4, 6, 8, 10)
TAUS = (0.5, 0.6, 0.7)
AGGS = ("max", "sum")
LABELS = ("allow", "strict")
GATES = (("none", 0.0),
         ("agree", 0.3), ("agree", 0.4), ("agree", 0.5), ("agree", 0.6),
         ("nb_margin", 0.5), ("nb_margin", 0.7), ("nb_margin", 0.9),
         ("nb_top1cos", 0.6), ("nb_top1cos", 0.7), ("nb_top1cos", 0.8),
         ("t_margin", 0.5), ("t_margin", 0.7), ("t_margin", 0.9))


def cid(src, agg, label, tau, gate):
    return f"{src}|{agg}|{label}|t{tau:.2f}|{gate[0]}{gate[1]:.2f}"


def build_configs():
    out = []
    for agg in AGGS:
        out.append(dict(id=cid("train", agg, "allow", 0.0, ("none", 0.0)),
                        src="train", agg=agg, label="allow", tau=0.0, gate=("none", 0.0)))
    for src in ("pseudo", "train+pseudo"):
        for agg in AGGS:
            for label in LABELS:
                for tau in TAUS:
                    for gate in (GATES if src == "train+pseudo" else (("none", 0.0),)):
                        out.append(dict(id=cid(src, agg, label, tau, gate), src=src, agg=agg,
                                        label=label, tau=tau, gate=gate))
    for src in ("oracle", "train+oracle"):
        for agg in AGGS:
            for tau in TAUS:
                for gate in (GATES if src == "train+oracle" else (("none", 0.0),)):
                    out.append(dict(id=cid(src, agg, "allow", tau, gate), src=src, agg=agg,
                                    label="allow", tau=tau, gate=gate))
    return out


def merge_truth_rank(base_rank, base_len, flags, n_ins=5):
    """Truth rank after the shipped merge: n_ins new candidates at output ranks 2,4,6,8,10.

    base_rank is 1-based rank of the truth in the base list (0 = absent). flags[j] says the
    j-th inserted candidate is metric-identical to the truth (a tier twin / the answer itself).
    Base entries other than base_rank are non-truth (base_rank is the first match).
    """
    if base_len <= 0:
        return 0
    n_ins = max(0, min(int(n_ins), len(POSITIONS)))
    pos = set(POSITIONS[:n_ins])
    out = []
    bi = ni = 0
    while bi < base_len or ni < n_ins:
        rank = len(out) + 1
        if rank in pos and ni < n_ins:
            out.append(("n", ni))
            ni += 1
        elif bi < base_len:
            out.append(("b", bi))
            bi += 1
        else:
            break
    for i, (kind, idx) in enumerate(out[:25], 1):
        if kind == "b" and base_rank > 0 and idx == base_rank - 1:
            return i
        if kind == "n" and idx < len(flags) and flags[idx]:
            return i
    return 0


def score_ranks(rank):
    return 1.0 / rank if 1 <= rank <= 25 else 0.0
