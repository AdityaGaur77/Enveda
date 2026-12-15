"""Independent source-composition audit for the 100 frozen AN-ORIGIN queries."""
from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "work/an_origin"
pop = pd.read_parquet(HERE / "work/big_depth_population.parquet")
keys = sorted(pop.key.astype(str).unique())
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "ingest_lib"],
                     filters=[("inchikey14", "in", keys)])
tr["inchikey14"] = tr.inchikey14.astype(str)
sources = tr.groupby("inchikey14").ingest_lib.apply(lambda x: sorted(set(x.astype(str)))).to_dict()
only = [k for k in keys if sources.get(k) == ["enveda-180"]]
with_env = [k for k in keys if "enveda-180" in sources.get(k, [])]
other = {k: sources.get(k, []) for k in keys if k not in set(only)}
san = set(pop.sanpier_key.astype(str))
raw = set(keys)
ref = pd.read_parquet(OUT / "library_smiles.parquet", columns=["inchikey14"])
refkeys = set(ref.inchikey14.astype(str))
payload = dict(n_queries=len(keys), only_enveda180=len(only), containing_enveda180=len(with_env),
               other_sources=other, raw_query_keys_in_reference=len(raw & refkeys),
               canonical_sanpier_keys_in_reference=len(san & refkeys),
               raw_canonical_same_key=len(raw & san),
               source_rows_for_queries=int(len(tr)))
(OUT / "source_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
