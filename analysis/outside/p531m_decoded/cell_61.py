# Final checks: the analog channel finished, and submission.csv has exactly the sample's molecule ids with at most 25 answers each.
import csv as _v66ag_csv, json as _v66ag_json
from pathlib import Path as _v66ag_proof_path
_v66ag_work = _v66ag_proof_path('/kaggle/working')
_v66ag_file = _v66ag_work / 'submission.csv'
_v66ag_analog = _v66ag_work / 'analog_cands.json'
assert _v66ag_analog.is_file(), 'V66AG analog channel did not finish'
_v66ag_n_analog = len(_v66ag_json.loads(_v66ag_analog.read_text()))
assert _v66ag_n_analog > 0, 'V66AG analog channel returned no candidates'
with (_v66ag_file.open(encoding='utf8', newline='') as _pred,
      (COMP / 'sample_submission.csv').open(encoding='utf8', newline='') as _sample):
    _pred_rows = list(_v66ag_csv.DictReader(_pred))
    _sample_ids = {r['molecule_id'] for r in _v66ag_csv.DictReader(_sample)}
assert len(_pred_rows) == len(_sample_ids) and {r['molecule_id'] for r in _pred_rows} == _sample_ids
assert all(len(r['smiles'].split(';')) <= 25 for r in _pred_rows)
print(f'submission.csv ready: {len(_pred_rows)} rows, analog candidates for {_v66ag_n_analog} molecules')