"""Does FIORA add to the config-R GLACIER ensemble on the 248-molecule panel?

Inputs: work/fiora/panel_scores.json (panel_fiora.py), work/fiora/panel_glacier.json (panel_glacier.py).
Per molecule (>= 2 candidates, truth has an FP score): MRR of z(FP) + l z(GL) [+ m z(FIORA)], GL = raw mean of the stock
and ft2 GLACIER scores (GL_ENS 'raw'), l = 1.25 (config R). Pessimistic ties, as in the GLACIER panel eval.

python analysis/fiora/panel_combine.py
"""
import json

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
L_GL = 1.25


def _z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    z = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    z[~ok] = 0.0
    return z


def rr_of(s, ti):
    s = np.asarray(s, float); t = s[ti]
    return 1.0 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def main():
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    fio = json.load(open(f'{ROOT}/work/fiora/panel_scores.json'))
    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    res = {}

    def add(k, v):
        res.setdefault(k, []).append(v)
    for m in panel:
        cs = m['cands']
        if len(cs) < 2:
            continue
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        fp = np.array([c['fp'] for c in cs], float)
        if not np.isfinite(fp[ti]):
            continue
        sm = [c['smiles'] for c in cs]
        st = np.array([gl['stock'].get(m['mid'], {}).get(s, np.nan) for s in sm])
        f2 = np.array([gl['ft2'].get(m['mid'], {}).get(s, np.nan) for s in sm])
        g = np.nanmean(np.vstack([st, f2]), 0) if np.isfinite(st).any() or np.isfinite(f2).any() else np.full(len(sm), np.nan)
        fd = [fio.get(m['mid'], {}).get(s, {}) for s in sm]
        fmh = np.array([d.get('[M+H]+', np.nan) for d in fd])
        fneg = np.array([d.get('[M-H]-', np.nan) for d in fd])
        fall = np.array([np.nanmean([d.get('[M+H]+', np.nan), d.get('[M-H]-', np.nan)]) if d else np.nan for d in fd])
        has_mh = np.isfinite(g[ti])
        grp = 'with [M+H]+' if has_mh else ('no [M+H]+, has [M-H]-' if np.isfinite(fneg[ti]) else 'other')
        add((grp, 'FP alone'), rr_of(fp, ti))
        if grp == 'with [M+H]+':
            base = _z(fp) + L_GL * _z(g)
            add((grp, 'FP + GLACIER ens (config R)'), rr_of(base, ti))
            add((grp, 'GLACIER ens alone'), rr_of(np.where(np.isfinite(g), g, -1), ti))
            add((grp, 'FIORA [M+H]+ alone'), rr_of(np.where(np.isfinite(fmh), fmh, -1), ti))
            for mu in (0.25, 0.5, 1.0):
                add((grp, f'R + {mu} FIORA [M+H]+'), rr_of(base + mu * _z(fmh), ti))
                add((grp, f'R + {mu} FIORA [M+H]+ & [M-H]-'), rr_of(base + mu * _z(fall), ti))
            g3 = np.nanmean(np.vstack([st, f2, fmh]), 0)
            add((grp, 'FP + 3-member raw mean (stock, ft2, FIORA)'), rr_of(_z(fp) + L_GL * _z(g3), ti))
        elif grp == 'no [M+H]+, has [M-H]-':
            for mu in (0.5, 1.0, 2.0):
                add((grp, f'FP + {mu} FIORA [M-H]-'), rr_of(_z(fp) + mu * _z(fneg), ti))
    for (grp, k), v in sorted(res.items()):
        print(f'{grp:24s} | {k:44s} | n {len(v):3d} | MRR {np.mean(v):.4f} | top1 {np.mean([x == 1 for x in v]):.3f}')


if __name__ == '__main__':
    main()
