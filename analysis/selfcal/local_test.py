"""Local test of selfcal_cell.sc_run on a copied commit-run workspace. py -3.11 -I -X utf8 analysis/selfcal/local_test.py"""
import json, shutil, hashlib, sys
from pathlib import Path
import pandas as pd
root = Path(__file__).resolve().parents[2]; W = root / 'analysis/selfcal/work/npl05c'
g = {'__name__': 'selfcal_test'}; exec((root / 'kaggle/p500/selfcal_cell.py').read_text(encoding='utf-8'), g)
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
test = str(root / 'data/test.parquet')
# 1) dry mode (commit run: no evidence file)
before = h(W / 'submission.csv'); a = g['sc_run'](str(W), test, False)
print('[selfcal] DRY', json.dumps(a)); assert h(W / 'submission.csv') == before and (W / 'selfcal_dry.csv').exists()
# 2) live, synthetic evidence: VT molecules alternate lib 1.0 / 0.0, all-negative mode forced via notrestpos -> use a copy
L = W.parent / 'npl05c_live'; shutil.rmtree(L, ignore_errors=True); shutil.copytree(W, L)
R = json.load(open(L / 'vt_lists.json')); ids = pd.read_csv(L / 'submission.csv').molecule_id.tolist()
lib = {m: (1.0 if i % 2 else 0.0) for i, m in enumerate(R)}
pd.DataFrame({'molecule_id': ids, 'library_max': [lib.get(m, 0.0) for m in ids]}).to_parquet(L / 'frozen_candidate_evidence.parquet')
before = h(L / 'submission.csv'); a = g['sc_run'](str(L), test, True)
print('[selfcal] LIVE', json.dumps(a)); assert a['decision'] == 'keep' and h(L / 'submission.csv') == before
# 3) live, forced apply (min_gain -1, min_dev 1, current c1 lowered so a stricter c1 wins) -> write path + checks
rule = {'mode': 'score', 'c': 1.0, 'c1': -50.0, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}
sys.path.insert(0, str(L / 'vt_channel')); import vt_core   # pretend VT ran with this rule: rewrite submission.csv from it
pre = pd.read_csv(L / 'submission_before_vt.csv', dtype=str, keep_default_na=False); sub = pre.copy()
sub['smiles'] = [';'.join(vt_core.merge(x.split(';'), R[m], rule)) if m in R else x for m, x in zip(pre.molecule_id, pre.smiles)]
sub.to_csv(L / 'submission.csv', index=False); before = h(L / 'submission.csv')
a = g['sc_run'](str(L), test, True, rule, min_gain=0.5, min_dev=1)
assert a['decision'] == 'apply' and h(L / 'submission.csv') != before and (L / 'submission_before_selfcal.csv').exists()
new_sub = pd.read_csv(L / 'submission.csv', dtype=str, keep_default_na=False)
moved = [m for m, x, y in zip(sub.molecule_id, sub.smiles, new_sub.smiles) if x != y]
assert lib and all(lib.get(m, 0.0) < 0.825 for m in moved), moved   # only non-library molecules change
print('[selfcal] FORCED', json.dumps(a))
