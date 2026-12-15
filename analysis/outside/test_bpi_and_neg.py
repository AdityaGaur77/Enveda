import pandas as pd, numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Fragments

# 1. Test BPI(60)/BPI(20) correlation with structural lability within same-formula isomers (enveda-180 timsTOF)
tr = pd.read_parquet("data/train.parquet", columns=["ingest_lib", "inchikey14", "molecular_formula", "normalized_smiles", "adduct", "collision_energy_ev", "base_peak_intensity"])
tims = tr[(tr.ingest_lib == "enveda-180") & (tr.adduct == "[M+H]+")].copy()
tims["ce"] = tims.collision_energy_ev.apply(lambda x: ",".join(str(int(v)) for v in x) if x is not None else "")
tims = tims[tims.ce.isin(["20", "60"])]
piv = tims.pivot_table(index=["inchikey14", "molecular_formula", "normalized_smiles"], columns="ce", values="base_peak_intensity", aggfunc="median").dropna().reset_index()
piv["r60_20"] = np.log10((piv["60"] + 1) / (piv["20"] + 1))

# Sample 5000 molecules in multi-isomer formulas
fcounts = piv.molecular_formula.value_counts()
multi = piv[piv.molecular_formula.isin(fcounts[fcounts >= 4].index)].head(6000).copy()

feats = []
for smi in multi.normalized_smiles:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        feats.append((np.nan,)*6)
        continue
    feats.append((
        rdMolDescriptors.CalcNumRotatableBonds(m),
        rdMolDescriptors.CalcFractionCSP3(m),
        rdMolDescriptors.CalcNumAromaticRings(m),
        rdMolDescriptors.CalcNumRings(m),
        Fragments.fr_ester(m) + Fragments.fr_amide(m) + Fragments.fr_ether(m),
        rdMolDescriptors.CalcTPSA(m),
    ))
F = pd.DataFrame(feats, columns=["rotb", "fsp3", "arom_rings", "rings", "labile_fg", "tpsa"], index=multi.index)
multi = pd.concat([multi, F], axis=1).dropna()
# Within-formula demeaned correlations!
for col in ["rotb", "fsp3", "arom_rings", "rings", "labile_fg", "tpsa"]:
    dx = multi[col] - multi.groupby("molecular_formula")[col].transform("mean")
    dy = multi["r60_20"] - multi.groupby("molecular_formula")["r60_20"].transform("mean")
    r = np.corrcoef(dx, dy)[0, 1]
    print(f"Within-formula corr(log10(BPI60/BPI20), {col:10s}) = {r:+.4f} (n={len(multi)})")

# Also check pairwise same-formula ordering AUC from BPI(60)/BPI(20) vs aromatic rings - rotb
rng = np.random.default_rng(0)
wins, tot = 0, 0
for fm, g in multi.groupby("molecular_formula"):
    if len(g) < 2: continue
    arr_y = g.r60_20.values
    arr_x = (g.arom_rings - 0.3 * g.rotb).values
    for i in range(len(g)):
        for j in range(i+1, len(g)):
            if abs(arr_y[i] - arr_y[j]) > 0.3 and abs(arr_x[i] - arr_x[j]) > 0.5:
                tot += 1
                if (arr_y[i] > arr_y[j]) == (arr_x[i] > arr_x[j]):
                    wins += 1
print(f"Pairwise same-formula accuracy (|d_log_bpi|>0.3): {wins}/{tot} = {wins/max(tot,1):.3f}")

# 2. Check test.parquet adduct coverage by GLACIER/ICEBERG
t = pd.read_parquet("data/test.parquet")
mols = t.groupby("molecule_id").adduct.apply(set)
has_mh = mols.apply(lambda s: "[M+H]+" in s).sum()
has_pos_ice = mols.apply(lambda s: bool(s & {"[M+H]+", "[M+Na]+"})).sum()
has_neg = mols.apply(lambda s: bool(s & {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"})).sum()
neg_only = mols.apply(lambda s: not bool(s & {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+"})).sum()
dual_mode = mols.apply(lambda s: bool(s & {"[M+H]+", "[M+Na]+"}) and bool(s & {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"})).sum()
print(f"\ntest.parquet (400 mols): has_[M+H]+={has_mh}, ICE_covered={has_pos_ice}, has_neg={has_neg}, neg_only={neg_only}, dual_mode={dual_mode}")
