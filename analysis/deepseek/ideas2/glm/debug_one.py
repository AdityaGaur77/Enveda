# IDEAS2-glm debug: inspect one molecule's CE20/40/60 rows directly
import pandas as pd, numpy as np, math
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

TRAIN = r"C:\Users\adity\Downloads\Enveda\data\train.parquet"
df = pd.read_parquet(TRAIN, columns=["ingest_lib","inchikey14","molecular_formula","adduct",
                                     "ionization_mode","instrument_type","collision_energy_ev",
                                     "collision_energy_orig","num_peaks",
                                     "ms2_mzs","ms2_normalized_intensities"],
                     filters=[("instrument_type","==","timsTOF"),("adduct","==","[M+H]+"),
                              ("ionization_mode","==","positive")])
# a molecule with several rows
cnt = df.groupby("inchikey14").size()
ik = cnt[(cnt >= 4)].index[5]
d = df[df["inchikey14"] == ik]
print("molecule:", ik)
for r in d.itertuples():
    ev = r.collision_energy_ev
    print("- lib:", r.ingest_lib, "| ev:", ev, "| orig:", r.collision_energy_orig,
          "| npeaks col:", r.num_peaks, "| len(mzs):", len(r.ms2_mzs), "| len(ints):", len(r.ms2_normalized_intensities))
    print("   mzs[:8]:", list(r.ms2_mzs[:8]))
    print("   ints[:8]:", [round(float(x),4) for x in r.ms2_normalized_intensities[:8]])

# pick two rows with ev [20] and [60] and compute shared-bin stats
rows = {}
for r in d.itertuples():
    ev = r.collision_energy_ev
    if isinstance(ev, (list, tuple, np.ndarray)) and len(ev) == 1:
        rows[float(ev[0])] = (list(r.ms2_mzs), list(r.ms2_normalized_intensities))
print("single-CE rows found:", sorted(rows))
if 20.0 in rows and 60.0 in rows:
    for name in ("20","60"):
        mzs, ints = rows[float(name)]
        print(f"CE{name}: npeaks={len(mzs)}, max int={max(ints):.3f}, min int={min(ints):.6f}")
    def vec(mzs, ints):
        b = {}
        for mz, it in zip(mzs, ints):
            if float(it) < 1e-4: continue
            k = round(float(mz)/0.01)
            b[k] = max(b.get(k,0.0), float(it))
        return b
    v20, v60 = vec(*rows[20.0]), vec(*rows[60.0])
    shared = set(v20) & set(v60)
    print("bins: |v20|=", len(v20), "|v60|=", len(v60), "shared=", len(shared))
    def cos(x,y):
        num = sum(math.sqrt(v*y[k]) for k,v in x.items() if k in y)
        return num / math.sqrt(sum(x.values())*sum(y.values()))
    print("cos(v60, v20) =", round(cos(v60,v20),3))
    # compare with another molecule at CE20
    other = df[(df["inchikey14"] != ik)].head(50)
    for r2 in other.itertuples():
        ev = r2.collision_energy_ev
        if isinstance(ev, (list, tuple, np.ndarray)) and len(ev)==1 and float(ev[0])==20.0:
            vb = vec(list(r2.ms2_mzs), list(r2.ms2_normalized_intensities))
            print("cos(v60, OTHER CE20", r2.inchikey14[:14], ") =", round(cos(v60,vb),3),
                  "| other npk=", len(vb))
            break
