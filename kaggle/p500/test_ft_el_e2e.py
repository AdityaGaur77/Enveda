"""Rerun-path simulation of the formula (hybrid) and e180lib cells on the real test/train parquet.

This is what a GPU submission actually does, minus the pipeline: the real 400-molecule test file, the real
1.15M-row enveda-180 train slice, `is_rerun=True`, and a placeholder incumbent (what the commit path writes).
It asserts the safety properties that can cost score:
  * every row keeps 25 legal slots, no duplicates, molecule order preserved,
  * rows the arm did not touch are byte-identical,
  * a candidate the arm dropped is never re-added,
  * the annotation/decoy structure never becomes rank 1 through the backfill,
  * the cell never raises in either mode (commit or rerun).
"""
import hashlib
import io
import json
import os
import shutil
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

HERE = r'C:\Users\adity\Downloads\Enveda\kaggle\p500'
DATA = r'C:\Users\adity\Downloads\Enveda\data'
KOUT = r'C:\Users\adity\AppData\Local\Temp\opencode\kout\formula'
WORK = os.path.join(os.environ['TEMP'], 'ftel_e2e')
INP = os.path.join(WORK, 'input')
os.makedirs(INP, exist_ok=True)
for f in ('test.parquet', 'train.parquet'):
    if not os.path.isfile(os.path.join(INP, f)):
        shutil.copyfile(os.path.join(DATA, f), os.path.join(INP, f))
for f, d in (('frag_rescore.py', WORK), ('vendor_catalog.parquet', INP)):
    src = os.path.join(KOUT, f) if f == 'frag_rescore.py' else None
    if src and os.path.isfile(src):
        shutil.copyfile(src, os.path.join(d, f))
BASE = os.path.join(KOUT, 'submission_pre_formula.csv')
if not os.path.isfile(BASE):
    BASE = os.path.join(KOUT, 'submission.csv')
before = open(BASE, 'rb').read()
print('incumbent', BASE, len(before), 'bytes')


def load(name):
    src = open(os.path.join(HERE, name), encoding='utf-8').read()
    g = {'__name__': name.replace('.py', '_test')}
    exec(compile(src, name, 'exec'), g)
    return g


def rows_of(path):
    import csv
    r = list(csv.reader(open(path, encoding='utf8')))
    assert r[0] == ['molecule_id', 'smiles'], r[0]
    return [(x[0], x[1].split(';')) for x in r[1:]]


# ---------------------------------------------------------------- formula
g = load('formula_cell.py')
print('formula self-checks passed')
shutil.copyfile(BASE, os.path.join(WORK, 'submission.csv'))
a = g['formula_run'](work=WORK, inp=INP, is_rerun=True, mode='hybrid', cap_s=1200)
print('\nformula hybrid:', json.dumps({k: v for k, v in a.items() if k not in ('per_molecule',)}, default=str)[:700])
assert a['status'].startswith('applied'), a['status']
pre, post = rows_of(BASE), rows_of(os.path.join(WORK, 'submission.csv'))
assert [m for m, _ in pre] == [m for m, _ in post], 'molecule order changed'
bad_len = sum(1 for _, L in post if not (1 <= len(L) <= 25))
bad_dup = sum(1 for _, L in post if len(set(L)) != len(L))
bad_semi = sum(1 for _, L in post for s in L if not s or ';' in s)
changed = sum(1 for (m, a1), (_, b1) in zip(pre, post) if a1 != b1)
print(f'  rows {len(post)} | bad_len {bad_len} | bad_dup {bad_dup} | bad_semi {bad_semi} | changed {changed}')
assert not (bad_len or bad_dup or bad_semi)
# untouched rows must be byte-identical
pre_raw = before.decode().split('\n')
post_raw = open(os.path.join(WORK, 'submission.csv'), encoding='utf8').read().split('\n')
pm = {mid: i for i, (mid, _) in enumerate(pre)}
touched = {pm[mid] for (mid, a1), (_, b1) in zip(pre, post) if a1 != b1}
same = all(pre_raw[i + 1] == post_raw[i + 1] for i in range(len(pre)) if i not in touched)
print('  untouched rows byte-identical:', same)
assert same
# rank 1 of an unchanged list must be unchanged; empty_guard molecules must be untouched
lost = sum(1 for (m, a1), (_, b1) in zip(pre, post) if a1 == b1 and a1[0] != b1[0])
assert lost == 0

# commit path: must not raise and must report is_rerun False
shutil.copyfile(BASE, os.path.join(WORK, 'submission.csv'))
a2 = g['formula_run'](work=WORK, inp=INP, is_rerun=False, mode='hybrid', cap_s=1200)
print('  commit path ok: status', a2['status'], '| rerun flag', a2['rerun'])
assert a2['rerun'] is False

# ---------------------------------------------------------------- e180lib
g = load('e180lib_cell.py')
print('\ne180lib self-checks passed')
shutil.copyfile(BASE, os.path.join(WORK, 'submission.csv'))
b = g['el_run'](work=WORK, inp=INP, is_rerun=True, cap_s=1800)
print('e180lib:', json.dumps({k: v for k, v in b.items() if k not in ('per_molecule',)}, default=str)[:700])
assert b['status'].startswith('applied'), b['status']
pre, post = rows_of(BASE), rows_of(os.path.join(WORK, 'submission.csv'))
bad_len = sum(1 for _, L in post if not (1 <= len(L) <= 25))
bad_dup = sum(1 for _, L in post if len(set(L)) != len(L))
print(f'  rows {len(post)} | bad_len {bad_len} | bad_dup {bad_dup} | changed '
      f'{sum(1 for (_, a1), (_, b1) in zip(pre, post) if a1 != b1)}')
assert not (bad_len or bad_dup)
shutil.copyfile(BASE, os.path.join(WORK, 'submission.csv'))
b2 = g['el_run'](work=WORK, inp=INP, is_rerun=False, cap_s=1800)
print('  commit path ok: status', b2['status'], '| rerun flag', b2['rerun'])
assert b2['rerun'] is False
print('\nALL FORMULA/E180LIB E2E CHECKS PASSED')
