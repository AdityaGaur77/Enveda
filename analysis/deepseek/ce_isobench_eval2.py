# Round 2: consistent ensembles + the exact test CE pattern (20,40,60) + per-library leak-free breakdown.
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
B = ROOT / 'work/isobench'
out = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    out.append(s)
    print(s, flush=True)


bench = json.load(open(B / 'bench.json'))
S = {}
for f in ('scores_glacier.json', 'scores_glacier_each.json'):
    S.update(json.load(open(B / f)))
p('scorers:', sorted(S))
assert 'glacier' in S and 'glacier_each' in S

msg = pd.read_csv(ROOT / 'ext/massspecgym/MassSpecGym.tsv', sep='\t')
msg_train = set(msg.inchikey.str[:14][msg.fold == 'train'])


def rr(v, ti):
    s = np.nan_to_num(np.asarray(v, float), nan=-1e9)
    t = s[ti]
    return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


rows = []
for m in bench:
    if len(m['cands']) < 2:
        continue
    ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
    ces = set()
    for sp in m['spectra']:
        v = [float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]
        if len(v) > 1:
            ces.add(tuple(sorted(set(v))))
    pop = np.array([c['pop'] for c in m['cands']], float)
    rec = dict(mid=m['mid'], lib=m['lib'], leak=m['key'] in msg_train, ti=ti,
               pat=(20.0, 40.0, 60.0) in ces, anymulti=bool(ces), pop=pop)
    for n, d in S.items():
        dd = d.get(m['mid'], {}) or {}
        rec[n] = np.array([np.nan if dd.get(c['smiles']) is None else dd[c['smiles']] for c in m['cands']], float)
    rows.append(rec)

p(f'molecules with >=2 cands: {len(rows)}; leak-free: {sum(not r["leak"] for r in rows)}; '
  f'with a (20,40,60) spectrum: {sum(r["pat"] for r in rows)} '
  f'(leak-free {sum(r["pat"] and not r["leak"] for r in rows)})')


def block(label, sel):
    sub = [r for r in rows if sel(r)]
    p(f'\n== {label}: n={len(sub)} ==')
    if not sub:
        return
    for n in ('glacier', 'glacier_each'):
        p(f'  {n:16s} MRR {np.mean([rr(r[n], r["ti"]) for r in sub]):.4f}   '
          f'pop+0.5z {np.mean([rr(r["pop"] + 0.5 * z(r[n]), r["ti"]) for r in sub]):.4f}')
    d = np.array([rr(r['glacier_each'], r['ti']) - rr(r['glacier'], r['ti']) for r in sub])
    p(f'  paired each-ens - current-ens: mean {d.mean():+.4f}, changed {int((d != 0).sum())}, '
      f'wins {int((d > 0).sum())} / losses {int((d < 0).sum())}')
    if (d != 0).any():
        rng = random.Random(0)
        bs = np.array([np.mean([d[rng.randrange(len(d))] for _ in range(len(d))]) for _ in range(4000)])
        p(f'  90% CI [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]  p(d>0)={np.mean(bs > 0):.3f}')


block('ALL leak-free', lambda r: not r['leak'])
block('leak-free + (20,40,60) spectrum (exact test pattern)', lambda r: not r['leak'] and r['pat'])
block('leak-free + any multi-CE', lambda r: not r['leak'] and r['anymulti'])
for lib in sorted({r['lib'] for r in rows}):
    block(f'{lib} leak-free', lambda r, L=lib: not r['leak'] and r['lib'] == L)

# sanity: on single-CE-only molecules the two variants must be identical
sub = [r for r in rows if not r['anymulti']]
same = all(np.array_equal(np.nan_to_num(r['glacier'], nan=-9), np.nan_to_num(r['glacier_each'], nan=-9)) for r in sub)
p(f'\nsanity single-CE-only (n={len(sub)}): glacier == glacier_each everywhere: {same}')

(ROOT / 'analysis/deepseek/work/ce_isobench_eval2.txt').write_text('\n'.join(out), encoding='utf-8')
p('\nsaved analysis/deepseek/work/ce_isobench_eval2.txt')
