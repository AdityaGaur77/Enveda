# IDEAS2-glm debug: rebuild bulk VEC for 3 pairs and print raw cosines
import pandas as pd, numpy as np, math, random
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
random.seed(0)

TRAIN = r"C:\Users\adity\Downloads\Enveda\data\train.parquet"

light = pd.read_parquet(TRAIN, columns=["inchikey14","normalized_smiles","molecular_formula",
                                        "adduct","ionization_mode","instrument_type",
                                        "collision_energy_ev"])
tt = light[(light["instrument_type"]=="timsTOF") & (light["adduct"]=="[M+H]+") &
           (light["ionization_mode"]=="positive")].copy()

def ce_scalar(v):
    if isinstance(v,(list,tuple,np.ndarray)):
        return float(v[0]) if len(v)==1 else None
    if isinstance(v,(int,float)) and not pd.isna(v):
        return float(v)
    return None

tt["ce"] = tt["collision_energy_ev"].map(ce_scalar)
tt = tt[tt["ce"].isin([20.0,40.0,60.0])]
have = tt.groupby(["inchikey14","ce"]).size().unstack(fill_value=0)
elig = set(have[(have[20.0]>0)&(have[40.0]>0)&(have[60.0]>0)].index)
meta = tt[tt["inchikey14"].isin(elig)].drop_duplicates("inchikey14")[["inchikey14","normalized_smiles","molecular_formula"]]

# three same-formula pairs with far-apart structures
fc = meta["molecular_formula"].value_counts()
forms = [f for f,n in fc.items() if 2 <= n <= 12]
picked = []
for f in forms:
    sub = meta[meta["molecular_formula"]==f]
    if len(sub) >= 2:
        iks = list(sub["inchikey14"])[:2]
        picked.append((f, iks[0], iks[1]))
    if len(picked) == 3:
        break
need = set()
for f,a,b in picked: need.add(a); need.add(b)

spec = pd.read_parquet(TRAIN, columns=["inchikey14","collision_energy_ev","ms2_mzs","ms2_normalized_intensities"],
                       filters=[("instrument_type","==","timsTOF"),("adduct","==","[M+H]+"),
                                ("ionization_mode","==","positive")])
print("rows before isin:", len(spec))
spec = spec[spec["inchikey14"].isin(need)]
print("rows after isin:", len(spec))
spec["ce"] = spec["collision_energy_ev"].map(ce_scalar)
print("ce value counts:", spec["ce"].value_counts(dropna=False).to_dict())
spec = spec[spec["ce"].isin([20.0,40.0,60.0])]
print("rows before dedup:", len(spec))
# how many duplicates per (ik, ce)?
dupc = spec.groupby(["inchikey14","ce"]).size()
print("dup distribution:", dupc.value_counts().to_dict())
spec = spec.drop_duplicates(subset=["inchikey14","ce"])

def to_vec(mzs, ints):
    b = {}
    for mz, it in zip(mzs, ints):
        if float(it) < 1e-4: continue
        k = round(float(mz)/0.01)
        b[k] = max(b.get(k,0.0), float(it))
    return b

def cos_bins(x,y):
    if not x or not y: return 0.0
    num = sum(math.sqrt(v*y[k]) for k,v in x.items() if k in y)
    dx, dy = sum(x.values()), sum(y.values())
    return num/math.sqrt(dx*dy) if dx>0 and dy>0 else 0.0

VEC = {}
for r in spec.itertuples():
    VEC[(r.inchikey14, float(r.ce))] = to_vec(list(r.ms2_mzs), list(r.ms2_normalized_intensities))

for f,a,b in picked:
    va20, va60 = VEC[(a,20.0)], VEC[(a,60.0)]
    vb20, vb60 = VEC[(b,20.0)], VEC[(b,60.0)]
    print(f"\npair formula={f}")
    print("  A:", a, "| B:", b)
    print("  cos(A60,A20)=", round(cos_bins(va60,va20),3), " |v|=", len(va20), len(va60))
    print("  cos(A60,B20)=", round(cos_bins(va60,vb20),3))
    print("  cos(A20,B20)=", round(cos_bins(va20,vb20),3))
    print("  cos(B60,B20)=", round(cos_bins(vb60,vb20),3), " cos(B60,A20)=", round(cos_bins(vb60,va20),3))
