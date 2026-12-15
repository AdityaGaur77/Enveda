# IDEAS2-glm debug: exact bulk reproduction, print per-direction cosines for first pairs
import pandas as pd, numpy as np, math, random
from rdkit import RDLogger, DataStructs, Chem
from rdkit.Chem import AllChem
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

fc = meta["molecular_formula"].value_counts()
cand_forms = set(fc[(fc>=2)&(fc<=12)].index)
meta_g = meta[meta["molecular_formula"].isin(cand_forms)]

inchi_to_fp = {}
for ik, smi in zip(meta_g["inchikey14"], meta_g["normalized_smiles"]):
    m = Chem.MolFromSmiles(smi)
    if m is None: continue
    inchi_to_fp[ik] = AllChem.GetMorganFingerprintAsBitVect(m, 1, nBits=512)

pairs, random_pairs = [], []
for form, iks in meta_g.groupby("molecular_formula")["inchikey14"]:
    iks = [k for k in iks if k in inchi_to_fp]
    if len(iks) < 2: continue
    for i in range(len(iks)):
        for j in range(i+1, len(iks)):
            tan = DataStructs.TanimotoSimilarity(inchi_to_fp[iks[i]], inchi_to_fp[iks[j]])
            if tan >= 0.6:
                pairs.append((iks[i], iks[j], tan))
            elif tan < 0.4 and len(random_pairs) < 400:
                random_pairs.append((iks[i], iks[j], tan))
print("pairs:", len(pairs), "random:", len(random_pairs))
if len(pairs) > 1500:
    random.shuffle(pairs)
    pairs = pairs[:1500]

need = set()
for a,b,_ in pairs + random_pairs:
    need.add(a); need.add(b)

spec = pd.read_parquet(TRAIN, columns=["inchikey14","collision_energy_ev","ms2_mzs","ms2_normalized_intensities"],
                       filters=[("instrument_type","==","timsTOF"),("adduct","==","[M+H]+"),
                                ("ionization_mode","==","positive")])
spec = spec[spec["inchikey14"].isin(need)]
spec["ce"] = spec["collision_energy_ev"].map(ce_scalar)
spec = spec[spec["ce"].isin([20.0,40.0,60.0])].drop_duplicates(subset=["inchikey14","ce"])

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
print("VEC size:", len(VEC))

def have_all(ik):
    return all(VEC.get((ik,c)) for c in (20.0,40.0,60.0))

def trace(a, b, tan, label):
    print(f"\n[{label}] tan={tan:.2f} A={a} B={b} have_all={have_all(a) and have_all(b)}")
    for qce in (40.0, 60.0):
        for q, r in ((a,b),(b,a)):
            qa = VEC[(q,qce)]; ra, rb = VEC[(q,20.0)], VEC[(r,20.0)]
            ca, cb = cos_bins(qa,ra), cos_bins(qa,rb)
            selfwins = ca > cb
            print(f"  qce={qce:.0f} q={'A' if q==a else 'B'}: cos(q,{ 'A' if q==a else 'B'}20)={ca:.3f} "
                  f"cos(q,{'B' if q==a else 'A'}20)={cb:.3f} selfwins={selfwins} truth_is_self={q==a}")

n_iso = n_rnd = 0
for a,b,tan in pairs:
    if have_all(a) and have_all(b):
        trace(a,b,tan,"ISO")
        n_iso += 1
    if n_iso == 3: break
for a,b,tan in random_pairs:
    if have_all(a) and have_all(b):
        trace(a,b,tan,"RND")
        n_rnd += 1
    if n_rnd == 3: break

# and the aggregate acc over the first 100 of each, computed inline
def acc_of(pairs_set, k, nmax):
    qce = 40.0 if k == "d20" else 60.0
    oks = []
    for a,b,tan in pairs_set[:nmax]:
        if not (have_all(a) and have_all(b)): continue
        ok = True; decided = 0
        for q, r in ((a,b),(b,a)):
            qa = VEC[(q,qce)]; ra, rb = VEC[(q,20.0)], VEC[(r,20.0)]
            if qa and ra and rb:
                ca, cb = cos_bins(qa,ra), cos_bins(qa,rb)
                if ca != cb:
                    decided += 1
                    if (ca > cb) != (q == a):
                        ok = False
            else:
                ok = False
        if decided:
            oks.append(ok)
    return float(np.mean(oks)), len(oks)

for label, pset in (("ISO", pairs), ("RND", random_pairs)):
    for k in ("d20","d40"):
        a, n = acc_of(pset, k, 100)
        print(f"{label} {k} first-100 acc={a:.3f} n={n}")
