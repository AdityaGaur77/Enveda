"""End-to-end rerun-path simulation of vcat_cell on a real test file + the real catalog.

This is as close to the scoring rerun as we can get without a GPU: real `test.parquet`, the real vendor catalog,
a 400x25 submission, `is_rerun=True`, and the cell's own harness. It checks the invariants that actually matter:
  * ranks 1-5 are byte-identical for every molecule (the paying region),
  * every row keeps 25 slots, no duplicates, same molecule set,
  * the audit says applied and reports moved_rank5 == 0,
  * the placeholder/commit path does not silently look like a success.
"""
import hashlib
import io
import json
import os
import shutil
import sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

HERE = r'C:\Users\adity\Downloads\Enveda\kaggle\p500'
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, 'vcat_cell.py'), encoding='utf-8').read()
g = {'__name__': 'vcat_e2e'}
exec(compile(src, 'vcat_cell.py', 'exec'), g)

WORK = os.path.join(os.environ['TEMP'], 'vcate2e')
INP = os.path.join(WORK, 'input')
os.makedirs(INP, exist_ok=True)
shutil.copyfile(r'C:\Users\adity\Downloads\Enveda\data\test.parquet', os.path.join(INP, 'test.parquet'))
shutil.copyfile(r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet',
                os.path.join(INP, 'vendor_catalog.parquet'))
base = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out\vcat\submission_pre_vcat.csv'
shutil.copyfile(base, os.path.join(WORK, 'submission.csv'))
before = open(os.path.join(WORK, 'submission.csv'), 'rb').read()

for mode in ('tail', 'novel', 'wide'):
    g['_VC_MODE'] = mode
    shutil.copyfile(base, os.path.join(WORK, 'submission.csv'))
    a = g['vc_run'](work=WORK, inp=INP, is_rerun=True, enabled=True, cap_s=600)
    print('\n>>', mode, json.dumps({k: a[k] for k in a if k not in ('status',)}, default=str)[:400])
    assert a['status'] == 'applied', a
    assert a.get('is_rerun') is True
    assert a['moved_rank5'] == 0 and a['moved_rank2'] == 0, 'insertion touched the paying region'
    import csv
    pre = list(csv.reader(io.StringIO(before.decode())))
    post = list(csv.reader(open(os.path.join(WORK, 'submission.csv'), encoding='utf8')))
    assert [r[0] for r in pre] == [r[0] for r in post]
    bad_len = bad_dup = bad_head = 0
    for p, q in zip(pre[1:], post[1:]):
        a1, b1 = p[1].split(';'), q[1].split(';')
        if len(b1) != 25:
            bad_len += 1
        if len(set(b1)) != len(b1):
            bad_dup += 1
        if a1[:5] != b1[:5]:
            bad_head += 1
    print(f'   rows {len(post) - 1} | bad_len {bad_len} | bad_dup {bad_dup} | ranks1-5 changed {bad_head}')
    assert bad_len == 0 and bad_dup == 0 and bad_head == 0

# invariants of the promotion arms on the same real file (these are the ones that can cost score)
import csv
pre = list(csv.reader(io.StringIO(before.decode())))
for mode in ('promote', 'class3'):
    g['_VC_MODE'] = mode
    shutil.copyfile(base, os.path.join(WORK, 'submission.csv'))
    a = g['vc_run'](work=WORK, inp=INP, is_rerun=True, enabled=True, cap_s=600)
    post = list(csv.reader(open(os.path.join(WORK, 'submission.csv'), encoding='utf8')))
    lost = sum(1 for p, q in zip(pre[1:], post[1:]) if p[1].split(';')[-1] not in q[1].split(';'))
    print(f'\n>> {mode}: fired {a.get("fired")} changed {a.get("changed")} skipped {a.get("skipped_ambiguity")}'
          f'/{a.get("skipped_pool")} | rows {len(post) - 1} | tail candidate dropped in {lost} rows')

# the commit path must be labelled, not silently identical to a rerun
g['_VC_MODE'] = 'tail'
shutil.copyfile(base, os.path.join(WORK, 'submission.csv'))
a2 = g['vc_run'](work=WORK, inp=INP, is_rerun=False, enabled=True, cap_s=600)
print('\n>> commit-path audit is_rerun =', a2.get('is_rerun'), '| status', a2['status'])
assert a2.get('is_rerun') is False
print('\nALL E2E CHECKS PASSED')
