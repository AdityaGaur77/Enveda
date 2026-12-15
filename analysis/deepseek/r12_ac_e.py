"""What are the 'e'-prefix structures, and do they cover hidden-test molecules we currently miss?

1. Dump the 'e' subset with names/provenance.
2. Locate our produced top-25 lists for the 400 test molecules (runlogs / probe outputs).
3. For each test molecule with an 'e' match at 3/5 ppm, report whether that key is in our list and at what rank.
"""
import pathlib, json, glob, os
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet').drop_duplicates('k14').reset_index(drop=True)
props['prefix'] = props.uid.str.split('_').str[0]
print('uid examples:')
for p in sorted(props.prefix.unique()):
    print('  ', p, props[props.prefix == p].uid.head(4).tolist())

e = props[props.prefix == 'e']
print(f"\n'e' subset: {len(e)} structures; formula carbon median {e.formula.str.extract(r'C(\\d+)')[0].astype(float).median():.0f}")
print(e[['uid', 'formula', 'k14', 'smi']].head(30).to_string(index=False))

# names? check if a names file exists in the repo
import urllib.request
for rel in ('data/spectra_metadata.tsv.gz',):
    pass

# --- find our produced lists for the test set
print('\n--- searching for produced test lists ---')
cands = []
for pat in ('analysis/deepseek/work/**/*.parquet', 'analysis/probes/work/**/*.parquet',
            'analysis/deepseek/work/**/*.json', 'analysis/deepseek/work/**/*.csv'):
    cands += glob.glob(str(ROOT / pat), recursive=True)
hits = []
for f in cands:
    try:
        if os.path.getsize(f) > 400_000_000:
            continue
    except OSError:
        continue
    bn = os.path.basename(f).lower()
    if any(t in bn for t in ('final25', 'top25', 'submission', 'pred', 'cand', 'list', 'rank')):
        hits.append((os.path.getsize(f), f))
hits.sort(reverse=True)
for s, f in hits[:40]:
    print(f'  {s/1e6:9.2f} MB  {os.path.relpath(f, ROOT)}')
print('total parquet/csv/json scanned:', len(cands))
