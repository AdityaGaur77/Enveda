# CE distribution in the actual query data (test.parquet = the p514-kz query spectra; train.parquet for context)
# and in the isobench spectra. Read-only.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
out = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    out.append(s)
    print(s, flush=True)


def ce_stats(name, df):
    p(f'\n== {name}: {len(df)} rows ==')
    for col in ('collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units'):
        if col not in df.columns:
            p(f'  {col}: ABSENT')
            continue
    if 'collision_energy_ev' not in df.columns:
        return
    ce = df['collision_energy_ev']
    n_multi = int(ce.map(lambda v: isinstance(v, (list, np.ndarray)) and len(v) > 1).sum())
    n_single = int(ce.map(lambda v: isinstance(v, (list, np.ndarray)) and len(v) == 1).sum())
    n_null = int(ce.isna().sum() + ce.map(lambda v: v is None or (isinstance(v, float) and np.isnan(v))).sum()
                 - (ce.isna().sum() if ce.isna().any() else 0))
    p(f'  collision_energy_ev: multi-value {n_multi} ({n_multi/len(df):.1%}), single-value {n_single} '
      f'({n_single/len(df):.1%}), null/other {len(df) - n_multi - n_single} ({(len(df)-n_multi-n_single)/len(df):.1%})')
    vals = []
    buckets = {}
    multi_means = []
    for v in ce:
        if isinstance(v, (list, np.ndarray)) and len(v):
            arr = [float(x) for x in v if np.isfinite(float(x))]
            if not arr:
                continue
            m = float(np.mean(arr))
            multi_means.append((len(arr), tuple(sorted(set(arr)))))
            b = float(np.round(m / 5.0) * 5.0)
            buckets[b] = buckets.get(b, 0) + 1
            vals.extend(arr)
    if buckets:
        tot = sum(buckets.values())
        p('  bucket(round(mean/5)*5) histogram (top 10):')
        for b, c in sorted(buckets.items(), key=lambda kv: -kv[1])[:10]:
            p(f'    {b:6.1f} eV: {c:7d} ({c/tot:.1%})')
    from collections import Counter
    pat = Counter(n for n, _ in multi_means)
    p('  list-length pattern:', dict(sorted(pat.items())[:8]))
    pats = Counter(tuple(sorted(set(v))) for _, v in multi_means)
    p('  distinct-CE-set pattern (top 8):', [f'{k}:{c}' for k, c in pats.most_common(8)])
    if 'collision_energy_orig_units' in df.columns:
        p('  units:', df['collision_energy_orig_units'].value_counts(dropna=False).head(5).to_dict())
    if 'instrument_type' in df.columns:
        p('  instruments:', df['instrument_type'].value_counts(dropna=False).head(5).to_dict())


te = pd.read_parquet(ROOT / 'data/test.parquet')
ce_stats('data/test.parquet (visible test = p514-kz queries)', te)
tr = pd.read_parquet(ROOT / 'data/train.parquet')
ce_stats('data/train.parquet', tr)

# isobench spectra CEs
bench = json.load(open(ROOT / 'work/isobench/bench.json'))
n_multi = n_one = n_nan = 0
pat = {}
for m in bench:
    for sp in m['spectra']:
        v = sp.get('ce_ev') or []
        v = [float(x) for x in v if np.isfinite(float(x))] if isinstance(v, list) else []
        if len(v) > 1:
            n_multi += 1
            pat[tuple(sorted(set(v)))] = pat.get(tuple(sorted(set(v))), 0) + 1
        elif len(v) == 1:
            n_one += 1
        else:
            n_nan += 1
p(f'\n== isobench bench.json: {len(bench)} molecules ==')
p(f'  spectra ce_ev: multi {n_multi}, single {n_one}, none {n_nan}')
p('  multi patterns (top 8):', [f'{k}:{c}' for k, c in sorted(pat.items(), key=lambda kv: -kv[1])[:8]])

(ROOT / 'analysis/deepseek/work/ce_data_check.txt').write_text('\n'.join(out), encoding='utf-8')
