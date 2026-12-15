# Leak-free re-eval of the isobench GLACIER CE variants:
#   glacier_stock / glacier_ft2   = per-spectrum prediction at ce_bucket(mean(ce_ev))  <- CURRENT p514-kz behavior
#   glacier_each_stock / _ft2     = merged-CE query vs merge of one prediction per listed CE <- the task's alternative
# Leak-free = truth InChIKey14 not in the MassSpecGym train fold (ext/massspecgym/MassSpecGym.tsv).
# MRR with pessimistic ties (eval_bench.rr). Paired deltas + bootstrap CI over molecules.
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
p('scorers loaded:', sorted(S))

msg = pd.read_csv(ROOT / 'ext/massspecgym/MassSpecGym.tsv', sep='\t')
msg_train = set(msg.inchikey.str[:14][msg.fold == 'train'])
p(f'MSG train fold: {len(msg_train)} inchikey14')

rows = []
for m in bench:
    if len(m['cands']) < 2:
        continue
    ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
    leak = m['key'] in msg_train
    multi = any(len([x for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]) > 1 for sp in m['spectra'])
    rec = dict(mid=m['mid'], lib=m['lib'], leak=leak, multi=multi, ti=ti)
    pop = np.array([c['pop'] for c in m['cands']], float)
    rec['pop'] = pop
    for name, d in S.items():
        dd = d.get(m['mid'], {}) or {}
        v = np.array([np.nan if dd.get(c['smiles']) is None else dd[c['smiles']] for c in m['cands']], float)
        rec[name] = v
    # covered = both variants scored the truth
    rec['scored'] = all(np.isfinite(rec[n][ti]).any() is False or True for n in ())  # placeholder, filled below
    rows.append(rec)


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


def fused(rec, gl_name, w=0.5):
    pop_ok = np.isfinite(rec['pop'])
    P = z(np.where(pop_ok, rec['pop'], np.nanmean(rec['pop']) if pop_ok.any() else 0.0))
    return P + w * z(rec[gl_name])


NAMES = ['glacier_stock', 'glacier_ft2', 'glacier_each_stock', 'glacier_each_ft2', 'glacier_each']
FUSED = {f'pop+0.5*{n}': (n, 0.5) for n in ('glacier_stock', 'glacier_each')}

for label, sel in [('ALL (leak-free)', lambda r: not r['leak']),
                   ('ALL (leaky, for reference)', lambda r: r['leak']),
                   ('enveda-np (leak-free)', lambda r: not r['leak'] and r['lib'] == 'enveda-np-examples'),
                   ('multi-CE spectra only (leak-free)', lambda r: not r['leak'] and r['multi']),
                   ('single-CE only (leak-free)', lambda r: not r['leak'] and not r['multi'])]:
    sub = [r for r in rows if sel(r)]
    p(f'\n== {label}: n={len(sub)} ==')
    if not sub:
        continue
    for name in NAMES:
        p(f'  {name:22s} MRR {np.mean([rr(r[name], r["ti"]) for r in sub]):.4f}')
    for fname, (n, w) in FUSED.items():
        p(f'  {fname:22s} MRR {np.mean([rr(fused(r, n, w), r["ti"]) for r in sub]):.4f}')

# paired: each vs stock, per molecule, leak-free; bootstrap CI
for st, ea in (('glacier_stock', 'glacier_each_stock'), ('glacier_ft2', 'glacier_each_ft2')):
    sub = [r for r in rows if not r['leak'] and (st in r) and (ea in r)]
    d = np.array([rr(r[ea], r['ti']) - rr(r[st], r['ti']) for r in sub])
    changed = int((d != 0).sum())
    p(f'\n== paired {ea} - {st}: n={len(sub)}, changed={changed}, mean dMRR {d.mean():+.4f} ==')
    if changed:
        wins = int((d > 0).sum()); losses = int((d < 0).sum())
        p(f'  wins {wins} / losses {losses}')
        rng = random.Random(0)
        bs = []
        for _ in range(4000):
            idx = [rng.randrange(len(d)) for _ in range(len(d))]
            bs.append(d[idx].mean())
        lo, hi = np.percentile(bs, [5, 95])
        p(f'  90% CI [{lo:+.4f}, {hi:+.4f}]  p(d>0)={np.mean(np.array(bs) > 0):.3f}')

# where do the two variants differ at all?
diff_mids = set()
for st, ea in (('glacier_stock', 'glacier_each_stock'),):
    for r in rows:
        if st in r and ea in r:
            a, b = r[st], r[ea]
            same = np.all((np.isnan(a) & np.isnan(b)) | (a == b))
            if not same:
                diff_mids.add(r['mid'])
p(f'\nmolecules where any candidate score differs stock vs each: {len(diff_mids)} / {len(rows)}')

(ROOT / 'analysis/deepseek/work/ce_isobench_eval.txt').write_text('\n'.join(out), encoding='utf-8')
p('\nsaved analysis/deepseek/work/ce_isobench_eval.txt')
