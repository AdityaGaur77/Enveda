"""Scout: reproduce the bench_npc fused baseline and probe adduct consistency (idea 5 fuel)."""
import hashlib, json, collections, re
import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
D = f'{ROOT}/work/r1bench'
# neutral-atom deltas added to the neutral molecule mass, charge handled by proton mass shifts below
NEU = {'[M+H]+': 0.0, '[M-H]-': 0.0, '[M+Na]+': 22.98976928 - 1.00782503223,
       '[M+K]+': 38.96370649 - 1.00782503223, '[M+NH4]+': 18.034374 - 1.00782503223,
       '[M+Cl]-': 34.96885268 + 1.00782503223, '[M+FA-H]-': 46.005479 - 1.00782503223,
       '[M+H-H2O]+': 1.00782503223 - 2 * 15.99491461957 - 2 * 1.00782503223}
PROTON = 1.007276466621


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def mrr_tieavg(scores, y):
    """Tie-averaged MRR@25: expected 1/rank of the truth over tie orders."""
    s = np.asarray(scores, float)
    order = np.argsort(-s, kind='stable')
    ti = int(np.where(y[order] == 1)[0][0])
    ssorted = s[order]
    lo = ti
    while lo > 0 and ssorted[lo - 1] == ssorted[ti]:
        lo -= 1
    hi = ti
    while hi + 1 < len(ssorted) and ssorted[hi + 1] == ssorted[ti]:
        hi += 1
    b = hi - lo + 1
    return float(np.mean([1.0 / (lo + j + 1) for j in range(b)]))


def main():
    bench = json.load(open(f'{D}/bench_npc.json'))
    nn = json.load(open(f'{D}/scores_neural_best_validation_model_npc.json'))
    gl = json.load(open(f'{D}/scores_glacier_ftA_bench_npc.json'))
    groups = []
    for m in bench:
        s = nn.get(m['mid'])
        if not s:
            continue
        cs = [c for c in m['cands'] if c['key'] in s]
        if len(cs) < 2 or not any(c['truth'] for c in cs):
            continue
        gm = gl.get(m['mid']) or {}
        if not gm:
            continue
        groups.append(dict(mid=m['mid'], mass=m['mass'], formula=m['formula'],
                           sc=np.array([s[c['key']][2] for c in cs], float),
                           cos=np.array([s[c['key']][0] for c in cs], float),
                           fp=np.array([s[c['key']][1] for c in cs], float),
                           gl=np.array([gm.get(c['smiles'], np.nan) for c in cs], float),
                           pop=np.array([c['pop'] for c in cs], float),
                           y=np.array([int(c['truth']) for c in cs]),
                           nsp=len(m['spectra']), spectra=m['spectra'], cs=cs))
    print('covered molecules (nn+ftA):', len(groups))
    fused = [z(g['sc']) + z(np.nan_to_num(g['gl'], nan=np.nanmin(g['gl']))) + z(g['pop']) for g in groups]
    print('baseline fused MRR@25 (tie-avg): %.4f  rank1 acc %.3f' % (
        np.mean([mrr_tieavg(f, g['y']) for f, g in zip(fused, groups)]),
        np.mean([g['y'][np.argmax(f)] for f, g in zip(fused, groups)])))
    nn_only = [z(g['sc']) for g in groups]
    print('neural-only MRR: %.4f  gl-only MRR: %.4f  pop-only MRR: %.4f' % (
        np.mean([mrr_tieavg(f, g['y']) for f, g in zip(nn_only, groups)]),
        np.mean([mrr_tieavg(z(np.nan_to_num(g['gl'], nan=np.nanmin(g['gl']))), g['y']) for g in groups]),
        np.mean([mrr_tieavg(z(g['pop']), g['y']) for g in groups])))
    par = [int(hashlib.md5(g['mid'].encode()).hexdigest(), 16) % 2 for g in groups]
    print('md5 parity split:', collections.Counter(par))
    print('rows per molecule:', dict(sorted(collections.Counter(g['nsp'] for g in groups).items())))

    # --- adduct consistency probe (idea 5 fuel) ---
    ppm, bad = [], []
    n_checked = 0
    for g in groups:
        m0 = g['mass']
        for s in g['spectra']:
            add = s.get('adduct')
            if add not in NEU:
                continue
            n_checked += 1
            prec = float(s.get('prec'))
            theo = m0 + NEU[add]
            if add == '[M+H]+':
                theo = m0 + PROTON
            if add == '[M-H]-':
                theo = m0 - PROTON
            e = (prec - theo) / theo * 1e6
            ppm.append(e)
            if abs(e) > 20:
                alts = []
                for a2, nd in NEU.items():
                    t2 = m0 + nd
                    if a2 == '[M+H]+':
                        t2 = m0 + PROTON
                    if a2 == '[M-H]-':
                        t2 = m0 - PROTON
                    e2 = (prec - t2) / t2 * 1e6
                    if abs(e2) < 15:
                        alts.append((a2, round(e2, 1)))
                bad.append((g['mid'], add, round(e, 1), alts))
    ppm = np.array(ppm)
    print('spectra checked (known adduct, z<=1):', n_checked,
          'median ppm %.2f  p1 %.1f p99 %.1f' % (np.median(ppm), np.percentile(ppm, 1), np.percentile(ppm, 99)))
    print('spectra |ppm|>20:', len(bad))
    for b in bad[:15]:
        print('  ', b)


if __name__ == '__main__':
    main()
