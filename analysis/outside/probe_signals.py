import json, re, base64, lzma, glob
import pandas as pd, numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# 1. Inspect p524 cell 34 config & cell 7/32 headers
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
s34 = "".join(nb["cells"][34]["source"])
m = re.search(r"b85decode\('([^']+)'\)", s34)
dec34 = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")
# Print lines mentioning VT_CFG or strat or restpos
for i, l in enumerate(dec34.splitlines()):
    if any(k in l for k in ["VT_CFG", "VT_RULE", "strat", "restpos", "STRAT", "LIB_MAX", "DIRECT"]):
        print(f"VT L{i+1}: {l[:120]}")

# 2. Check score_key vs official metric order (RemoveStereo before vs after Tautomer)
te = rdMolStandardize.TautomerEnumerator()
def key_stereo_first(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return ""
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(te.Canonicalize(m))[:14]

def key_taut_first(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return ""
    m2 = te.Canonicalize(m)
    Chem.RemoveStereochemistry(m2)
    return Chem.MolToInchiKey(m2)[:14]

# Check on 2000 NP smiles from train.parquet (enveda-np-examples + pluskal_ms2)
tr = pd.read_parquet("data/train.parquet", columns=["ingest_lib", "normalized_smiles", "inchikey14"])
np_smis = tr[tr.ingest_lib == "enveda-np-examples"].normalized_smiles.dropna().unique()
diff_np = sum(key_stereo_first(s) != key_taut_first(s) for s in np_smis)
print(f"\nenveda-np-examples stereo_first != taut_first: {diff_np}/{len(np_smis)}")

# Check commit submission.csv files under kaggle/
for subp in glob.glob("kaggle/*/submission*.csv"):
    df = pd.read_csv(subp, dtype=str, keep_default_na=False)
    dups = 0
    for s in df.smiles:
        lst = [x for x in s.split(";") if x][:25]
        ks = [key_stereo_first(x) for x in lst]
        if len(set(ks)) < len(ks):
            dups += 1
    print(f"  {subp}: rows={len(df)}, lists_with_metric_dups={dups}")

# 3. Check test.parquet CE / base_peak_intensity and cross-molecule mass deltas
t = pd.read_parquet("data/test.parquet")
print("\n=== test.parquet base_peak_intensity & multi-CE ===")
print("non-null base_peak_intensity:", t.base_peak_intensity.notna().sum(), "min/max:", t.base_peak_intensity.min(), t.base_peak_intensity.max())
t["ce_str"] = t.collision_energy_ev.apply(lambda x: ",".join(str(int(v)) for v in x) if x is not None else "")
piv = t.pivot_table(index=["molecule_id", "adduct"], columns="ce_str", values="base_peak_intensity", aggfunc="median")
print("pivot shape (mol, adduct) x CE:", piv.shape)
has_20_60 = piv.dropna(subset=["20", "60"]) if ("20" in piv and "60" in piv) else pd.DataFrame()
print("pairs with both CE=20 and CE=60:", len(has_20_60))
if len(has_20_60) > 0:
    ratio = has_20_60["60"] / has_20_60["20"].clip(lower=1e-6)
    print("bpi(60)/bpi(20) quantiles:", np.quantile(ratio, [0.05, 0.25, 0.5, 0.75, 0.95]))

# Cross-molecule precursor deltas in test.parquet (possible in-source / congener pairs)
mols = t[t.adduct == "[M+H]+"].groupby("molecule_id").precursor_mz.median().sort_values()
vals = mols.values
deltas = [18.01056, 14.01565, 15.99491, 42.01056, 162.05282, 176.03209, 146.05791, 132.04226]
for d in deltas:
    cnt = 0
    for v in vals:
        if np.any(np.abs(vals - (v + d)) < 0.005):
            cnt += 1
    print(f"  [M+H]+ pair delta {d:8.5f} within 5 mDa: {cnt} molecules")
