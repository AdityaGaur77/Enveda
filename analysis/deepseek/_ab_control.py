"""Complete census of the enveda-180 molecules whose truth IS in Source A or B (the only true pairs that exist).

26 of 182,941 structures are in A, 2 in B; the random 3,000-molecule sample contains none of them, which is why
every band in extprec_ab.py's tables has 0 correct.  This script runs exactly those 28 molecules through the same
`run()` and records the cosine each one gets, so the report can say what the precision *would* be where truth exists.
"""
import json, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import extprec as E
import extprec_ab as AB

E.mk_scorer, E.mk_s7, E.mk_mw = E.make_keys()
pop = pq.read_table(E.TRAIN, columns=["inchikey14"],
                    filters=[("ingest_lib", "=", "enveda-180")]).to_pandas()
allkeys = set(pop.inchikey14.dropna().astype(str))

A = AB.load_A(); B = AB.load_B()
ak = (set(A["key"]) - {""}) & allkeys
bk = (set(B["key"]) - {""}) & allkeys
mols = E.load_queries(sorted(ak | bk), E.mk_scorer, E.mk_s7, E.mk_mw)
print(f"control: A-keys {len(ak)}, B-keys {len(bk)}, union {len(ak | bk)}, loaded {len(mols)}")

rows = []
for name, sets in (("A", [A]), ("B", [B]), ("A+B", [A, B])):
    refs = AB.merge(sets, name.split("+"))
    for variant, kw in (("base", dict(sqrt_int=True, floor_frac=0.0)),
                        ("floor", dict(sqrt_int=True, floor_frac=0.01))):
        df = AB.run(mols, refs, **kw)
        df["source"] = name; df["variant"] = variant
        rows.append(df)
        hp = df[df.mass_pass.fillna(False).astype(bool)]
        print(f"{name}/{variant}: mols {len(df)} hits {len(hp)} correct {int(hp.correct.sum())} "
              f"max {df.best_cos.max():.3f}")
        for lo, hi, lab in [(0.90, 1.01, "[0.90,1]"), (0.80, 0.88, "[0.80,0.88)"),
                            (0.78, 0.80, "[0.78,0.80)"), (0.72, 0.78, "[0.72,0.78)"),
                            (0.65, 0.72, "[0.65,0.72)"), (0.0, 0.65, "[0,0.65)")]:
            b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
            if len(b):
                print(f"    {lab:<12} n={len(b):>2} corr={int(b.correct.sum())}")

out = pd.concat(rows, ignore_index=True)
out.to_csv("analysis/deepseek/extprec_ab_control.csv", index=False)
print("wrote extprec_ab_control.csv", out.shape)
