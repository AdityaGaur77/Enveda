"""Build a tiny but structurally faithful subset of train.parquet for a CPU V11 run.

Creates analysis/deepseek/r5train/mini/{mini_train,mini_pool,mini_manifest}.parquet
so that the ORIGINAL `prep_scorer_v2_data.py` can produce a real (mini) data dir.

Design: pick 100 large same-formula groups; inside each group:
  1 val molecule (bench anchor), 24 decoy molecules (pool, never trained),
  the rest training molecules (<= 8 per group).
The 24 decoys per group give a 25-way same-formula bench that no training
molecule can leak into.
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis" / "deepseek" / "r5train" / "mini"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261207
N_GROUPS = 100
MAX_PER_GROUP = 70
N_DECOY = 24
N_TRAIN = 45
MAX_SPECS = 3

t0 = time.time()
pf = pq.ParquetFile(ROOT / "data" / "train.parquet")

# ---- pass 1: unique molecule -> formula, group sizes ----
ik_form: dict[str, str] = {}
for b in pf.iter_batches(batch_size=200_000, columns=["inchikey14", "molecular_formula"]):
    ik = b.column("inchikey14").to_pylist()
    fo = b.column("molecular_formula").to_pylist()
    for a, c in zip(ik, fo):
        if a not in ik_form:
            ik_form[a] = c
    del ik, fo, b
by_f = defaultdict(list)
for a, c in ik_form.items():
    by_f[c].append(a)
sizes = np.array([len(v) for v in by_f.values()])
print("molecules", len(ik_form), "formulas", len(by_f), flush=True)
print("groups 25..200:", int(((sizes >= 25) & (sizes <= 200)).sum()), flush=True)

rng = np.random.default_rng(SEED)
cand = [f for f, v in by_f.items() if 65 <= len(v) <= 400]
rng.shuffle(cand)
chosen = cand[:N_GROUPS]

plan_val: dict[str, str] = {}
plan_decoy: set[str] = set()
plan_train: set[str] = set()
for f in chosen:
    members = sorted(by_f[f])
    rng.shuffle(members)
    members = members[:MAX_PER_GROUP]
    plan_val[members[0]] = f
    plan_decoy.update(members[1:1 + N_DECOY])
    plan_train.update(members[1 + N_DECOY:1 + N_DECOY + N_TRAIN])
print("val", len(plan_val), "decoy", len(plan_decoy), "train", len(plan_train), flush=True)

keep_ik = set(plan_val) | plan_decoy | plan_train
np.save(OUT / "plan_val.npy", np.array(sorted(plan_val)))
with open(OUT / "plan_train.txt", "w") as fh:
    fh.write("\n".join(sorted(plan_train)))

# ---- pass 2: stream only the rows we need ----
cols = ["inchikey14", "normalized_smiles", "ingest_lib", "ionization_mode", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
rows = {c: [] for c in cols}
per_mol = defaultdict(int)
n_rows = n_keep = 0
for b in pf.iter_batches(batch_size=100_000, columns=cols):
    ikl = b.column("inchikey14").to_pylist()
    for i, a in enumerate(ikl):
        n_rows += 1
        if a not in keep_ik or per_mol[a] >= MAX_SPECS:
            continue
        mz = b.column("ms2_mzs")[i].as_py()
        it = b.column("ms2_normalized_intensities")[i].as_py()
        if mz is None or it is None or len(mz) != len(it) or len(mz) < 3:
            continue
        pm = b.column("precursor_mz")[i].as_py()
        if pm is None or not np.isfinite(pm) or pm <= 0:
            continue
        per_mol[a] += 1
        n_keep += 1
        for c in cols:
            v = b.column(c)[i].as_py()
            if c == "ingest_lib":
                v = "gnps"  # NP tag; avoids enveda-np-examples exclusion
            rows[c].append(v)
    del b
print("rows scanned", n_rows, "kept", n_keep, "mols with spectra", len(per_mol), flush=True)

import pyarrow as pa
tbl = pa.table({c: pa.array(rows[c]) for c in cols})
train_iks = {k for k in keep_ik if per_mol[k] > 0 and k not in plan_decoy}
mask = [k in train_iks for k in rows["inchikey14"]]
tbl = tbl.filter(pa.array(mask)).replace_schema_metadata(None)
pq.write_table(tbl, OUT / "mini_train.parquet")

# pool: decoys (in_pool=1). Needs key/smiles/src; take smiles from the pool of rows with spectra.
smi_of = {}
for k, s in zip(rows["inchikey14"], rows["normalized_smiles"]):
    smi_of.setdefault(k, s)
pool_keys = [k for k in plan_decoy if k in smi_of]
pq.write_table(
    pa.table({"key": pa.array(pool_keys),
              "smiles": pa.array([smi_of[k] for k in pool_keys]),
              "src": pa.array([3] * len(pool_keys), type=pa.int64())}),
    OUT / "mini_pool.parquet",
)

man_keys = sorted(plan_val)
pq.write_table(
    pa.table({"key": pa.array(man_keys), "split": pa.array(["validation"] * len(man_keys))}),
    OUT / "mini_manifest.parquet",
)
print("wrote", OUT / "mini_train.parquet", tbl.num_rows, "rows",
      "| pool", len(pool_keys), "| manifest", len(man_keys),
      "| val-with-spectra", sum(1 for k in plan_val if k in per_mol),
      "| %.1fs" % (time.time() - t0), flush=True)
