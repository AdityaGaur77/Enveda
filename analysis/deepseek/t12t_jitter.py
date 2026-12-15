"""T12_TAIL: the SKILL_RULE random-jitter control (convexity trap) on the same bench.

Base order score gets N(0, sigma); ranks 1-5 fixed (Idea 1 region), 6-25 re-sorted; 100 draws per sigma,
fit-selected sigma reported as the control an arm must beat.
"""
import json

import numpy as np

import t12t_bench as B

SIGMAS = (0.02, 0.05, 0.1, 0.2, 0.4)
DRAWS = 100


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def main():
    Q = B.load('nnpop', 0.25)
    h = np.array([d['h'] for d in Q])
    rng = np.random.default_rng(7)
    out = {}
    for sigma in SIGMAS:
        vals = []
        for _ in range(DRAWS):
            tot = 0.0
            for d in Q:
                n = len(d['S'])
                if n < 7:
                    continue
                s = np.asarray(d['base'], float) + rng.normal(0.0, sigma, n)
                o = [d['S'][i] for i in list(range(5)) + sorted(range(5, n), key=lambda i: (-s[i], i))]
                tot += delta_of(d, o)
            vals.append(tot)
        vals = np.array(vals)
        out[str(sigma)] = dict(mean=round(float(vals.mean()), 4), sd=round(float(vals.std(ddof=1)), 4),
                               p95=round(float(np.quantile(vals, 0.95)), 4))
        print('sigma', sigma, json.dumps(out[str(sigma)]))
    # fit-selected: best sigma on the fit half, price that sigma on test
    fit_pick = None
    for sigma in SIGMAS:
        tot = []
        rng2 = np.random.default_rng(7)
        for _ in range(DRAWS):
            t = 0.0
            for d in Q:
                n = len(d['S'])
                if n < 7 or d['h'] != 0:
                    continue
                s = np.asarray(d['base'], float) + rng2.normal(0.0, sigma, n)
                o = [d['S'][i] for i in list(range(5)) + sorted(range(5, n), key=lambda i: (-s[i], i))]
                t += delta_of(d, o)
            tot.append(t)
        if fit_pick is None or np.mean(tot) > fit_pick[1]:
            fit_pick = (sigma, float(np.mean(tot)))
    print('fit-selected sigma', fit_pick[0], 'fit mean', round(fit_pick[1], 4))
    # price that sigma on the test half
    rng3 = np.random.default_rng(17)
    tot = []
    for _ in range(DRAWS):
        t = 0.0
        for d in Q:
            n = len(d['S'])
            if n < 7 or d['h'] != 1:
                continue
            s = np.asarray(d['base'], float) + rng3.normal(0.0, fit_pick[0], n)
            o = [d['S'][i] for i in list(range(5)) + sorted(range(5, n), key=lambda i: (-s[i], i))]
            t += delta_of(d, o)
        tot.append(t)
    print('jitter control fit-selected: test mean', round(float(np.mean(tot)), 4),
          'p95', round(float(np.quantile(tot, 0.95)), 4))
    out['fit_selected'] = dict(sigma=fit_pick[0], fit_mean=round(fit_pick[1], 4),
                               test_mean=round(float(np.mean(tot)), 4),
                               test_p95=round(float(np.quantile(tot, 0.95)), 4))
    json.dump(out, open(B.W / 't12t_jitter.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
