"""Verify three facts for r12_leader.md:
1. Does a real Kaggle run log show the Documentation Prior actually LOADED
   (i.e. pool_popularity.csv carried src_spectral_library), or did it fall back
   to the neutral prior?
2. What does the popularity-prior bundle's MANIFEST_ANNOTATIONS.json contain?
3. Header of the bundled pool_popularity.csv.
"""
import glob
import json
import os
import re

ROOT = r'analysis'

print('=' * 70)
print('1. Documentation Prior in real run logs')
print('=' * 70)
pat = re.compile(r'Documentation Prior:|pool_popularity lookup exception|LOTUS Knowledge Base')
seen = 0
for p in glob.glob(os.path.join(ROOT, '**', '*.log'), recursive=True):
    try:
        with open(p, encoding='utf-8', errors='replace') as fh:
            for i, line in enumerate(fh, 1):
                if pat.search(line):
                    print('  %s:%d: %s' % (p, i, line.strip()[:200]))
                    seen += 1
    except Exception:
        pass
    if seen > 40:
        break
print('  total matching log lines:', seen)

print()
print('=' * 70)
print('2. MANIFEST_ANNOTATIONS.json')
print('=' * 70)
p = r'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/MANIFEST_ANNOTATIONS.json'
try:
    d = json.load(open(p, encoding='utf-8'))
    print(json.dumps(d, indent=2)[:4000])
except Exception as e:
    print('  error:', e)

print()
print('=' * 70)
print('3. bundled pool_popularity.csv header')
print('=' * 70)
import pandas as pd
p = r'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv'
df = pd.read_csv(p, nrows=3)
print('  columns:', list(df.columns))
print('  rows file size MB: %.1f' % (os.path.getsize(p) / 1e6))

print()
print('=' * 70)
print('4. does the live competition dataset differ? check any local copy of')
print('   pool_popularity.csv with src_spectral_library')
print('=' * 70)
for p in glob.glob(os.path.join(ROOT, '**', 'pool_popularity.csv'), recursive=True):
    cols = pd.read_csv(p, nrows=0).columns.tolist()
    print('  %s' % p)
    print('     src_spectral_library present:', 'src_spectral_library' in cols)
    print('     src_natural_product present:', 'src_natural_product' in cols)
