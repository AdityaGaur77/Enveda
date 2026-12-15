"""Production-path test: execute each appended cell exactly as the notebook does (__name__ == '__main__').

The earlier e2e test called `formula_run` / `el_run` directly, which never exercises the cell tail: the
PIPELINE_DONE gate, the session-time guard, the rerun label and the audit print. That tail is what actually runs
on a submission. This test drives all of it, three ways:
  1. rerun with PILINE_DONE=True  -> must apply and print an audit
  2. rerun with PIPELINE_DONE=False -> must keep the original bytes and say so
  3. session clock at 8.8 h       -> must keep the original bytes and say so
and it must never raise.
"""
import io
import json
import os
import shutil
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

HERE = r'C:\Users\adity\Downloads\Enveda\kaggle\p500'
KOUT = r'C:\Users\adity\AppData\Local\Temp\opencode\kout\formula'
WORK = os.path.join(os.environ['TEMP'], 'fttail')
INP = os.path.join(os.environ.get('TEMP', '.'), 'ftel_e2e', 'input')
os.makedirs(WORK, exist_ok=True)
if os.path.isfile(os.path.join(KOUT, 'frag_rescore.py')):
    shutil.copyfile(os.path.join(KOUT, 'frag_rescore.py'), os.path.join(WORK, 'frag_rescore.py'))
BASE = os.path.join(KOUT, 'submission_pre_formula.csv')
orig = open(BASE, 'rb').read()


def run_cell(fname, rerun, pipeline_done, age_s, mode=None):
    shutil.copyfile(BASE, os.path.join(WORK, 'submission.csv'))
    src = open(os.path.join(HERE, fname), encoding='utf-8').read()
    g = {'__name__': '__main__', 'ROOT': WORK, 'INPUT': INP, 'NB_T0': time.time() - age_s,
         'PIPELINE_DONE': pipeline_done, 'IS_RERUN': rerun}
    if mode:
        g['__builtins__'] = __builtins__
    exec(compile(src, fname, 'exec'), g)          # must not raise, in any configuration
    after = open(os.path.join(WORK, 'submission.csv'), 'rb').read()
    aud = g.get('_ft_audit') or g.get('_el_audit') or {}
    return dict(status=aud.get('status'), is_rerun=aud.get('is_rerun'), left=aud.get('left_s'),
                changed=(after != orig), keys=sorted(aud)[:6])


for fname, tag in (('formula_cell.py', 'formula'), ('e180lib_cell.py', 'e180lib')):
    print(f'\n== {tag} production tail')
    a = run_cell(fname, True, True, 600)
    print('  1 rerun, pipeline done     :', json.dumps(a, default=str)[:300])
    assert a['status'] and 'applied' in a['status'], a
    assert a['is_rerun'] is True, a
    b = run_cell(fname, True, False, 600)
    print('  2 rerun, pipeline NOT done :', json.dumps(b, default=str)[:300])
    assert b['status'].startswith('pipeline not done') and b['changed'] is False, b
    c = run_cell(fname, True, True, 8.8 * 3600)
    print('  3 rerun, 8.8 h into session :', json.dumps(c, default=str)[:300])
    assert c['status'].startswith('session time guard') and c['changed'] is False, c
    d = run_cell(fname, False, False, 600)
    print('  4 commit, pipeline NOT done:', json.dumps(d, default=str)[:300])
    assert d['is_rerun'] is False and d['changed'] is False, d

print('\nTAIL CHECKS PASSED for formula and e180lib (no raise, correct guard behaviour)')
