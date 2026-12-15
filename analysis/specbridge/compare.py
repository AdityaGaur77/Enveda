"""Like-for-like: SpecBridge vs the neural scorers on bench_npc (MassSpecGym-train-free NP bench), leak-filtered
against the SpecBridge training MGFs. Single signals + z-fusion with popularity, paired bootstrap 95% CI.

py -3.11 -I -X utf8 analysis/specbridge/compare.py --sb specbridge_msgym [--sb2 ...] [--keys work/specbridge/train_keys.json]
   [--drop any|train]   any = drop a molecule seen in ANY fold of ANY SpecBridge MGF (default); train = train folds only
"""
import argparse
import json

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/work/r1bench'


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def rr(y, s):
    return 1.0 / (1 + int(np.sum(s > s[y == 1][0])))


def hit(y, s):
    return float(y[np.argmax(s)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='bench_npc')
    ap.add_argument('--sb', nargs='+', required=True, help='score tags (scores_neural_<tag>_npc.json)')
    ap.add_argument('--nn', nargs='+', default=['best_validation_model', 'control'])
    ap.add_argument('--keys', default=f'{ROOT}/work/specbridge/train_keys.json')
    ap.add_argument('--drop', default='any', choices=['any', 'train', 'none'])
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    tag = a.bench.replace('bench', '')
    import pandas as pd
    msg = pd.read_csv(f'{ROOT}/ext/massspecgym/MassSpecGym.tsv', sep='\t', usecols=['inchikey', 'fold'])
    drop = set(msg.inchikey.str[:14][msg.fold == 'train'])
    if a.drop != 'none':
        K = json.load(open(a.keys))
        for name, folds in K.items():
            for f, ks in folds.items():
                if a.drop == 'any' or f == 'train':
                    drop |= set(ks)
    bench = json.load(open(f'{D}/{a.bench}.json'))
    S = {t: json.load(open(f'{D}/scores_neural_{t}{tag}.json')) for t in a.nn + a.sb}
    groups, n_drop = [], 0
    for m in bench:
        if m['key'] in drop:
            n_drop += 1
            continue
        if any(m['mid'] not in S[t] for t in S):
            continue
        cs = [c for c in m['cands'] if all(c['key'] in S[t][m['mid']] for t in S)]
        if len(cs) < 2 or not any(c['truth'] for c in cs):
            continue
        g = dict(y=np.array([int(c['truth']) for c in cs]), pop=np.array([c['pop'] for c in cs], float),
                 neg=all(s['mode'] == 'negative' for s in m['spectra']))
        for t in S:
            g[t] = np.array([S[t][m['mid']][c['key']][2] for c in cs])
        groups.append(g)
    print(f'{a.bench}: dropped {n_drop} (MSG train + SpecBridge MGFs, drop={a.drop}); kept {len(groups)} molecules, '
          f'cands mean {np.mean([len(g["y"]) for g in groups]):.1f}, negative-only {sum(g["neg"] for g in groups)}')
    rng = np.random.default_rng(0)

    def table(gs, label):
        if not gs:
            return
        n = len(gs)
        B = rng.integers(0, n, (a.boot, n))
        print(f'\n== {label}: n={n}  random top1 {np.mean([1 / len(g["y"]) for g in gs]):.3f}')
        fs = {'pop': lambda g: g['pop']}
        for t in a.nn + a.sb:
            fs[t] = (lambda t: lambda g: g[t])(t)
        for t in a.nn:
            fs[f'z({t})+z(pop)'] = (lambda t: lambda g: z(g[t]) + z(g['pop']))(t)
            for sb in a.sb:
                for w in (0.5, 1.0):
                    fs[f'z({t})+z(pop)+{w}z({sb})'] = (lambda t, sb, w: lambda g: z(g[t]) + z(g['pop']) + w * z(g[sb]))(t, sb, w)
        for sb in a.sb:
            fs[f'z({sb})+z(pop)'] = (lambda sb: lambda g: z(g[sb]) + z(g['pop']))(sb)
        R = {k: (np.array([hit(g['y'], f(g)) for g in gs]), np.array([rr(g['y'], f(g)) for g in gs])) for k, f in fs.items()}
        for k, (h, r) in R.items():
            print(f'  {k:60s} top1 {h.mean():.3f}  mrr {r.mean():.3f}')

        def delta(k1, k0):
            dh, dr = R[k1][0] - R[k0][0], R[k1][1] - R[k0][1]
            bh, br = dh[B].mean(1), dr[B].mean(1)
            print(f'  D {k1} - {k0}: top1 {dh.mean():+.3f} [{np.percentile(bh, 2.5):+.3f},{np.percentile(bh, 97.5):+.3f}]'
                  f'  mrr {dr.mean():+.3f} [{np.percentile(br, 2.5):+.3f},{np.percentile(br, 97.5):+.3f}]')
        print('  paired bootstrap 95% CI:')
        for t in a.nn:
            for sb in a.sb:
                delta(sb, t)
                for w in (0.5, 1.0):
                    delta(f'z({t})+z(pop)+{w}z({sb})', f'z({t})+z(pop)')
    table(groups, 'ALL')
    table([g for g in groups if not g['neg']], 'POSITIVE (has a positive spectrum)')
    table([g for g in groups if g['neg']], 'NEGATIVE only')


if __name__ == '__main__':
    main()
