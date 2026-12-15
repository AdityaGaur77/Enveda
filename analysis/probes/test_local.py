"""Local test of the built probe cells: py -3.14 -X utf8 analysis/probes/test_local.py <pool|vt|graft> <case>
Runs the LAST cell of kaggle/vt509-nist-probe<name> on a fresh copy of work/commit_out (a real commit-run output).
cases: commit (env unset), rerun (KAGGLE_IS_COMPETITION_RERUN=1), e004 (commit + the nn480-ctrl smoke e004 copied in),
       rerun_e004 (rerun + that e004), rerun_novt (rerun, vt_lists.json deleted)."""
import json, os, shutil, sys
from pathlib import Path
import pandas as pd

name, case = sys.argv[1], sys.argv[2]
H = Path(__file__).resolve().parent; W = H / 'work'
nb = json.load(open(H.parents[1] / 'kaggle' / f'vt509-nist-probe{name}' / f'casmi26-vt509-nist-probe{name}.ipynb', encoding='utf8'))
code = nb['cells'][-1]['source']
if name == 'graft':   # local only: Windows spawn cannot pickle exec'd functions -> one process
    assert code.count('is_rerun=_PR_RERUN)') == 1; code = code.replace('is_rerun=_PR_RERUN)', 'is_rerun=_PR_RERUN, procs=1)')
run = W / f'run_{name}_{case}'; shutil.rmtree(run, ignore_errors=True); shutil.copytree(W / 'commit_out', run)
if 'e004' in case:
    shutil.copy(W / 'e004_smoke_nn480ctrl.json', run / 'e004_candidate_inputs.json')
if case == 'rerun_novt':
    (run / 'vt_lists.json').unlink()
if case.startswith('rerun'):
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
before = (run / 'submission.csv').read_bytes()
g = {'__name__': 'probe_test', '_PR_WORK': str(run), '_PR_INP': str(W / 'input')}
err = None
try:
    exec(compile(code, f'probe_{name}', 'exec'), g)
except Exception as e:
    err = repr(e)
after = (run / 'submission.csv').read_bytes()
s = pd.read_csv(run / 'submission.csv', dtype=str, keep_default_na=False)
assert len(s) == 400 and s.smiles.str.split(';').map(len).between(1, 25).all()
real = s[s.smiles != 'C']
print(f'RESULT {name}/{case}: raised={err} changed={before != after} rows_with_candidates={len(real)} '
      f'audit_status={g.get("_pr_audit", {}).get("status")}')
for m, x in real.head(2).values:
    print('  ', m, x[:160])
