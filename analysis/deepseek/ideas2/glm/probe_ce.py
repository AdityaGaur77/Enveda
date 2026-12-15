# IDEAS2-glm probe: multi-CE / multi-row structure of train + test
import pandas as pd, numpy as np, os, collections
root = r"C:\Users\adity\Downloads\Enveda"

tr = pd.read_parquet(os.path.join(root, "data", "train.parquet"),
                     columns=["ingest_lib","inchikey14","instrument_type","adduct",
                              "collision_energy_ev","collision_energy_orig","num_peaks"])
print("train rows", len(tr))
print(tr["ingest_lib"].value_counts())
print("instrument_type:", tr["instrument_type"].value_counts(dropna=False).head(10).to_dict())

def ce_key(v):
    if v is None: return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(round(float(x),1) for x in v)
    try: return (round(float(v),1),)
    except Exception: return None

tr["cek"] = tr["collision_energy_ev"].map(ce_key)
tr["n_ce"] = tr["cek"].map(lambda t: (len(t) if t else 0))

tt = tr[tr["instrument_type"] == "timsTOF"]
print("timsTOF rows:", len(tt), "of", len(tr))
print("timsTOF libs:", tt["ingest_lib"].value_counts().to_dict())

# per inchikey14: how many distinct CE keys (merged steps count as one key each)
g = tt.groupby("inchikey14")["cek"].nunique()
print("molecules (timsTOF):", len(g))
print("rows-per-molecule dist:", g.describe().to_dict())
multi = (g >= 2).sum()
print("molecules with >=2 distinct CE keys:", multi)

# distinct CE keys overall
ckeys = collections.Counter()
for t in tt["cek"].head(200000):
    ckeys[t] += 1
print("top CE keys:", ckeys.most_common(8))

te = pd.read_parquet(os.path.join(root, "data", "test.parquet"),
                     columns=["molecule_id","adduct","ionization_mode","collision_energy_ev","instrument_type"])
print("test rows", len(te), "molecules", te["molecule_id"].nunique())
te["cek"] = te["collision_energy_ev"].map(ce_key)
gm = te.groupby("molecule_id").agg(nrows=("cek","size"), ncek=("cek","nunique"), nadd=("adduct","nunique"), nmode=("ionization_mode","nunique"))
print("test rows-per-molecule:", gm["nrows"].value_counts().sort_index().to_dict())
print("test mols >=2 rows:", int((gm["nrows"]>=2).sum()), " >=2 CE keys:", int((gm["ncek"]>=2).sum()),
      " >=2 adducts:", int((gm["nadd"]>=2).sum()), " both polarities:", int((gm["nmode"]>=2).sum()))
