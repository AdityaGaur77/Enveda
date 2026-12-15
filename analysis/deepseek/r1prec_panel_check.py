from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from r1prec_common import cohort, neutral_masses, panel, simulation_queries, validation_keys

validation = validation_keys()
query = simulation_queries(validation)
items = panel(validation, set(neutral_masses(query)))
all_validation = set()
for st_path in Path(r"C:\Users\adity\Downloads\Enveda\work").glob("out_v*/sim_truth.csv"):
    import pandas as pd
    truth = pd.read_csv(st_path)
    all_validation |= set(truth.loc[truth.key.astype(str).isin(validation), "key"].astype(str))
selected = {item["key"] for item in items}
print("validation truth keys", len(all_validation), "selected", len(selected))
print("missing", sorted(all_validation - selected))
print("cohorts", {c: sum(1 for item in items if cohort(item) == c) for c in ("all", "fair_class1", "fair_class2")})
print("candidate counts", sorted({len(item["smiles"]) for item in items}))
