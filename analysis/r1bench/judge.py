"""Rank-1 judge on the clean bench: single signals, a z-score blend grid, and a LightGBM lambdarank (5-fold by molecule).
Spectrum signals only (see build_r1.py --mix: popularity is not learnable on this bench).

python analysis/r1bench/judge.py [--bench bench_mix]
"""
import argparse
import json
import os

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/work/r1bench'


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def top1(groups, col):
    return float(np.mean([g['y'][np.argmax(col(g))] for g in groups]))


def mrr(groups, col):
    return float(np.mean([1.0 / (1 + int(np.sum(col(g) > col(g)[g['y'] == 1][0]))) for g in groups]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='bench_mix')
    ap.add_argument('--gl', default='stock', help='GLACIER scores tag (scores_glacier_<tag>_<bench>.json)')
    ap.add_argument('--nn', default='best_validation_model', help='neural scores tag (score_neural.py --name)')
    ap.add_argument('--pop', action='store_true', help='add the PubChem popularity signal (use with --bench bench_np)')
    ap.add_argument('--msg-clean', action='store_true', help='drop molecules in the MassSpecGym train fold (stock '
                    'GLACIER/ICEBERG trained on it; 1241 of the 2257 bench_np molecules)')
    a = ap.parse_args()
    msg_train = set()
    if a.msg_clean:
        import pandas as pd
        m = pd.read_csv(f'{ROOT}/ext/massspecgym/MassSpecGym.tsv', sep='\t', usecols=['inchikey', 'fold'])
        msg_train = set(m.inchikey.str[:14][m.fold == 'train'])
    tag = a.bench.replace('bench', '')
    bench = json.load(open(f'{D}/{a.bench}.json'))
    nn = json.load(open(f'{D}/scores_neural_{a.nn}{tag}.json'))
    gp = f'{D}/scores_glacier_{a.gl}_{a.bench}.json'
    gl = json.load(open(gp)) if os.path.exists(gp) else None
    groups = []
    for m in bench:
        s = nn.get(m['mid'])
        if not s or m['key'] in msg_train:
            continue
        cs = [c for c in m['cands'] if c['key'] in s]
        if len(cs) < 2 or not any(c['truth'] for c in cs):
            continue
        g = dict(y=np.array([int(c['truth']) for c in cs]),
                 cos=np.array([s[c['key']][0] for c in cs]), fp=np.array([s[c['key']][1] for c in cs]),
                 sc=np.array([s[c['key']][2] for c in cs]), pop=np.array([c['pop'] for c in cs], float))
        if gl is not None:
            gm = gl.get(m['mid']) or {}
            v = np.array([gm.get(c['smiles'], np.nan) for c in cs], float)
            g['gl'] = np.nan_to_num(v, nan=np.nanmin(v) if np.isfinite(v).any() else 0.0)
            g['has_gl'] = bool(gm)
        groups.append(g)
    print('molecules', len(groups), '| cands mean', np.mean([len(g['y']) for g in groups]).round(1))
    print(f"random   top1 {np.mean([1 / len(g['y']) for g in groups]):.3f}")
    for k in ('sc', 'cos', 'fp') + (('gl',) if gl is not None else ()):
        print(f'{k:8s} top1 {top1(groups, lambda g: g[k]):.3f}  mrr {mrr(groups, lambda g: g[k]):.3f}')
    if a.pop:   # bench_np only: rivals = 15 most popular + 15 look-alikes, so the pop weight here is a hint, not a value
        print(f"pop      top1 {top1(groups, lambda g: g['pop']):.3f}  mrr {mrr(groups, lambda g: g['pop']):.3f}")
        for wp in (0.25, 0.5, 1.0):
            f = lambda g: z(g['sc']) + wp * z(g['pop'])
            print(f'  z(nn) + {wp:4.2f} z(pop)  top1 {top1(groups, f):.3f}  mrr {mrr(groups, f):.3f}')
    if gl is None:
        return
    hg = [g for g in groups if g['has_gl']]
    print('with GLACIER scores:', len(hg))
    for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        f = lambda g: z(g['sc']) + w * z(g['gl'])
        print(f'  z(nn) + {w:4.2f} z(gl)  top1 {top1(hg, f):.3f}  mrr {mrr(hg, f):.3f}')
    if a.pop:
        for w in (0.5, 1.0, 2.0):
            for wp in (0.25, 0.5, 1.0):
                f = lambda g: z(g['sc']) + w * z(g['gl']) + wp * z(g['pop'])
                print(f'  z(nn) + {w:4.2f} z(gl) + {wp:4.2f} z(pop)  top1 {top1(hg, f):.3f}  mrr {mrr(hg, f):.3f}')
    import lightgbm as lgb

    def feats(g):
        cols = []
        for k in ('sc', 'cos', 'fp', 'gl') + (('pop',) if a.pop else ()):
            v = g[k]
            cols += [v, z(v), v - v.max(), np.argsort(np.argsort(-v)) / len(v)]
        return np.stack(cols, 1)
    rng = np.random.default_rng(0)
    fold = rng.integers(0, 5, len(hg))
    hits = []
    for f in range(5):
        tr = [g for g, k in zip(hg, fold) if k != f]
        te = [g for g, k in zip(hg, fold) if k == f]
        X = np.concatenate([feats(g) for g in tr]); y = np.concatenate([g['y'] for g in tr])
        r = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.05, num_leaves=15,
                           min_child_samples=50, lambdarank_truncation_level=3, verbose=-1)
        r.fit(X, y, group=[len(g['y']) for g in tr])
        hits += [g['y'][np.argmax(r.predict(feats(g)))] for g in te]
    print(f'  LGBM judge (5-fold)    top1 {np.mean(hits):.3f}')


if __name__ == '__main__':
    main()
