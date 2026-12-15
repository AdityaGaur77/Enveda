"""Probe 3: intensity scale, cold neighbor schema, SMARTS smoke test, train adducts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

# --- bench spectra: intensity normalization ---
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
mx = sp.ms2_normalized_intensities.apply(lambda a: float(np.max(a)) if len(a) else 0.0)
print("bench intensity max per spectrum:", mx.describe().to_dict())
print("sample adducts:", sp.adduct.astype(str).value_counts().to_dict())

# --- cold neighbor lists ---
for f in ["an_cold_enveda_neighbors.parquet", "an_cold2_neighbors.parquet"]:
    df = pd.read_parquet(ROOT / "analysis/deepseek/work" / f)
    print(f, len(df), df.columns.tolist(), "keys", df.key.nunique(),
          "neighbors/key", df.groupby("key").size().describe().to_dict())

# --- sanpier molecules for truth smiles ---
mol = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet",
                      columns=["key", "smiles", "split"])
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
j = pop.merge(mol, left_on="sanpier_key", right_on="key", how="left", suffixes=("", "_m"))
print("truth smiles present:", j.smiles.notna().sum(), "/", len(j))

# --- SMARTS smoke test on a handful of train structures ---
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

PATT = {
    "sugar6":   "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4][CX4][CX4][CX4]1",
    "sugar6me": "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4]([CH3])[CX4][CX4][CX4]1",
    "sugar5":   "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4][CX4][CX4]1",
    "glucA":    "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4]([CX3](=O)[OX2H1])[CX4][CX4][CX4]1",
    "malonyl":  "[#6][OX2][CX3](=O)[CX4;H2][CX3](=O)[OX2H1,OX2][#6]",
    "cooh":     "[CX3](=O)[OX2H1]",
    "ome":      "[OX2][CH3]",
    "ch3het":   "[CH3]~[#7,#8,#16]",
    "ch3aryl":  "[c][CH3]",
    "nh2":      "[NX3;H2]",
    "oh":       "[OX2H1]",
}
patt = {k: Chem.MolFromSmarts(v) for k, v in PATT.items()}
print("\nSMARTS parse ok:", {k: v is not None for k, v in patt.items()})

test = {
    "sucrose": "OC[C@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)[C@H](O)O[C@@H]2CO)[C@H](O)[C@@H](O)[C@H]1O",
    "rutin": "O=C(O)c1cc(O)c(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(O)c1O[C@H]3[C@H](O)[C@H](O)[C@@H](O)C(C)=C3O" ,
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
    "glycine": "NCC(=O)O",
    "methyl_ester": "COC(=O)CC(=O)O",
    "anisole": "COc1ccccc1",
    "lysine": "NCCCCC(N)C(=O)O",
    "nucleoside": "OC[C@H]1O[C@H]([C@H](O)[C@@H]1O)n1ccc(=O)[nH]c1",
    "malonate_mono": "CCOC(=O)CC(=O)O",
}
for name, smi in test.items():
    m = Chem.MolFromSmiles(smi)
    if m is None:
        print(name, "PARSE FAIL")
        continue
    hits = [k for k, p in patt.items() if m.HasSubstructMatch(p)]
    print(f"{name:16s} {hits}")
