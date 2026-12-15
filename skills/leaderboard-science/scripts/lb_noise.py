"""How much can a public leaderboard tell you? Quick numbers before spending a submission.

usage:
  python lb_noise.py --n-public 125 --n-total 400 [--score 0.54] [--item-sd 0.45] [--subs 229] [--k 20]
  python lb_noise.py --selftest

--n-public  items (queries, molecules, rows) scored on the public board
--n-total   all hidden items (public + private)
--item-sd   per-item std of the metric (MRR/accuracy per item is 0..1; ~0.45 is typical when many items are 0 or 1)
--subs      how many submissions you have made (winner's curse on the best public)
--k         hidden items a change would alter (from your offline estimate)
"""
import argparse, math, random, statistics


def flip(n_public, gain=1.0):
    """Board step for one item whose per-item score changes by `gain` (rank 2->1 under MRR = 0.5)."""
    return gain / n_public


def score_se(item_sd, n):
    return item_sd / math.sqrt(n)


def expected_public_hits(k, n_public, n_total):
    """Of k changed hidden items, how many land on the public part (mean, and P(none))."""
    p = n_public / n_total
    return k * p, (1 - p) ** k


def paired_se(deltas):
    """SE of the board difference between two submissions from per-item deltas (0 for unchanged items)."""
    n = len(deltas)
    return statistics.pstdev(deltas) / math.sqrt(n) if n > 1 else float('nan')


def winners_curse(n_subs, se, sims=4000, seed=0):
    """Expected optimism of the best of n_subs equal-quality submissions on a board with noise se.
    Correlated submissions (one-knob variants) have less independent noise; this is the upper bound."""
    rnd = random.Random(seed)
    return statistics.mean(max(rnd.gauss(0, se) for _ in range(n_subs)) for _ in range(sims // max(1, n_subs // 50)))


def report(a):
    f = flip(a.n_public)
    print(f'one rank-1 flip on the public board  = {f:.4f}  (rank 2->1 under MRR = {flip(a.n_public, .5):.4f})')
    print(f'one flip on the private board        = {flip(a.n_total - a.n_public):.4f}')
    se = score_se(a.item_sd, a.n_public)
    print(f'SE of one public score               = {se:.4f}  (sampling noise of the public subset itself)')
    gap = a.item_sd * math.sqrt(1 / a.n_public + 1 / (a.n_total - a.n_public))
    print(f'public vs private of ONE submission  : noise alone ~ +-{2 * gap:.3f} (95%); a larger gap = the parts differ')
    print('two submissions on the SAME items     : use paired_se(per-item deltas); for one-change variants only the'
          ' changed items count, so one flip (above) is the unit')
    if a.k:
        m, p0 = expected_public_hits(a.k, a.n_public, a.n_total)
        print(f'a change touching {a.k} hidden items hits ~{m:.1f} public items; P(public cannot see it at all) = {p0:.2f}')
    if a.subs:
        wc = winners_curse(a.subs, se)
        print(f'best of {a.subs} submissions is optimistic by up to ~{wc:.3f} (independent-noise bound)')
    print('rule: a public gain smaller than 2-3 flips on a change touching few items is not evidence. '
          'Decide with a trusted local validation; use the board to catch breakage.')


def selftest():
    assert abs(flip(125) - 0.008) < 1e-12
    assert abs(score_se(0.45, 125) - 0.0402) < 1e-3
    m, p0 = expected_public_hits(10, 125, 400)
    assert abs(m - 3.125) < 1e-9 and 0.02 < p0 < 0.03
    assert paired_se([0] * 99 + [1]) > 0
    assert winners_curse(1, 0.04) < 0.01 < winners_curse(200, 0.04)
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-public', type=int); ap.add_argument('--n-total', type=int)
    ap.add_argument('--score', type=float); ap.add_argument('--item-sd', type=float, default=0.45)
    ap.add_argument('--subs', type=int); ap.add_argument('--k', type=int); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    selftest() if a.selftest else report(a)
