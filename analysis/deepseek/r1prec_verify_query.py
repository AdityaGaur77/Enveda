from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from r1prec_common import query_spectra, validation_keys

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
validation = validation_keys()
query = query_spectra(validation, families=("out_v62",))
truth = pd.read_csv(ROOT / "work/out_v62-sim0_v1/sim_truth.csv")
truth = truth[truth.key.astype(str).isin(validation)]
expected = pd.read_parquet(ROOT / "work/msgpt/sim0_test.parquet")
expected["row"] = expected.spectrum_id.str[5:].astype(int)
failures = []
for row in truth.itertuples(index=False):
    actual_rows = set(query.loc[query.inchikey14 == row.ik, "row"].astype(int))
    expected_rows = set(expected.loc[expected.molecule_id == row.mid, "row"].astype(int))
    if actual_rows != expected_rows:
        failures.append((row.mid, sorted(actual_rows), sorted(expected_rows)))
print("validation shard-0 molecules checked", len(truth), "row-set mismatches", len(failures))
for failure in failures[:10]:
    print(failure)
assert not failures, failures
print("PASS: every selected spectrum row ID matches c04's persisted sim0_test.parquet")
