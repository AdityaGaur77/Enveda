"""Price a re-ranking idea on a validation set before it costs a submission.

usage:
  python price_idea.py prices.csv [--k 25] [--draws 2000] [--seed 0]
  python price_idea.py --selftest

prices.csv columns: item, base_rank, new_rank   (rank of the true answer, 1-based; 0 or empty = not in list)
Prints: delta MRR@k, fixes/hurts, a same-size random-change control (how often random moves of the same
items do as well), a split-half check, and a bootstrap CI. Use it on a SEALED half you did not tune on.

The control matters more than the CI: in CASMI26 many rules looked good until compared with random changes of
the same number of items. It does not correct for how many ideas you tried on the same bench: if you price 50
rules, expect ~2-3 to pass p<0.05 by chance - keep a count in the idea ledger and confirm on the sealed half.
"""
import argparse, csv, hashlib, random, statistics


def rr(rank, k):
    return 1.0 / rank if rank and 1 <= rank <= k else 0.0


def price(rows, k=25, draws=2000, seed=0):
    base = [rr(b, k) for _, b, _ in rows]
    new = [rr(n, k) for _, _, n in rows]
    d = [y - x for x, y in zip(base, new)]
    n = len(rows)
    changed = [i for i in range(n) if rows[i][1] != rows[i][2]]
    out = dict(n=n, changed=len(changed), delta=sum(d) / n,
               fixes=sum(x > 0 for x in d), hurts=sum(x < 0 for x in d))
    # control: move the true answer of len(changed) random items by a random step of the same sizes
    rnd = random.Random(seed)
    steps = [rows[i][2] - rows[i][1] if rows[i][1] and rows[i][2] else 0 for i in changed]
    ge = 0
    for _ in range(draws):
        idx = rnd.sample(range(n), len(changed)) if changed else []
        tot = 0.0
        for i, st in zip(idx, rnd.sample(steps, len(steps))):
            b = rows[i][1]
            nb = max(1, b + st) if b else b
            tot += rr(nb, k) - rr(b, k)
        ge += (tot / n) >= out['delta']
    out['p_random_ge'] = (ge + 1) / (draws + 1)
    # split-half by a stable hash of the item id
    h = [int(hashlib.md5(str(r[0]).encode()).hexdigest(), 16) % 2 for r in rows]
    out['half0'] = sum(x for x, g in zip(d, h) if g == 0) / max(1, h.count(0))
    out['half1'] = sum(x for x, g in zip(d, h) if g == 1) / max(1, h.count(1))
    bs = sorted(statistics.mean(rnd.choices(d, k=n)) for _ in range(draws))
    out['ci95'] = (bs[int(.025 * draws)], bs[int(.975 * draws)])
    return out


def read(path):
    R = []
    for r in csv.DictReader(open(path, encoding='utf8')):
        f = lambda v: int(float(v)) if v not in ('', None) else 0
        R.append((r['item'], f(r['base_rank']), f(r['new_rank'])))
    return R


def show(o):
    print(f"items {o['n']}, changed {o['changed']}: delta MRR {o['delta']:+.4f}  fixes {o['fixes']} hurts {o['hurts']}")
    print(f"random same-size changes do as well: p = {o['p_random_ge']:.4f}")
    print(f"split halves {o['half0']:+.4f} / {o['half1']:+.4f}   bootstrap 95% CI [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}]")
    verdict = ('GO (confirm on the sealed half)' if o['delta'] > 0 and o['p_random_ge'] < .05 and min(o['half0'], o['half1']) >= 0
               else 'NO-GO or unclear')
    print('verdict:', verdict)


def selftest():
    rows = [(f'm{i}', 2, 1) for i in range(10)] + [(f'x{i}', 1, 1) for i in range(90)]
    o = price(rows, draws=500)
    assert abs(o['delta'] - 0.05) < 1e-9 and o['fixes'] == 10 and o['hurts'] == 0, o
    assert o['p_random_ge'] < 0.05, o
    bad = [(f'm{i}', 1, 2) for i in range(10)] + [(f'x{i}', 3, 3) for i in range(90)]
    assert price(bad, draws=200)['delta'] < 0
    print('selftest ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='?'); ap.add_argument('--k', type=int, default=25)
    ap.add_argument('--draws', type=int, default=2000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    selftest() if a.selftest else show(price(read(a.csv), a.k, a.draws, a.seed))
