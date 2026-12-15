"""AN_ISO75 stage B: chemistry checks that decide whether a pair is a real isomer
difference or a representation/metric artefact."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, rdFMCS
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
R = Path(r"C:/Users/adity/Downloads/Enveda"); W = R/"analysis/deepseek/work"
d = pd.read_parquet(W/"iso75_pairs.parquet")

TE = rdMolStandardize.TautomerEnumerator()

def info(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return dict(ok=False)
    nrad = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    chg = sum(a.GetFormalCharge() for a in m.GetAtoms())
    try: inch = Chem.MolToInchi(m)
    except Exception: inch = ""
    try: key = Chem.InchiToInchiKey(inch)
    except Exception: key = ""
    try: tsmi = Chem.MolToSmiles(TE.Canonicalize(m))
    except Exception: tsmi = ""
    # InChI without stereo layers (/b /t /m /s) and without charge/proton layer (/q /p)
    base = inch
    for tag in ("/b", "/t", "/m", "/s", "/q", "/p", "/i"):
        if tag in base: base = base.split(tag)[0]
    return dict(ok=True, nrad=nrad, chg=chg, formula=rdMolDescriptors.CalcMolFormula(m),
                inchikey=key, inchi=inch, taut=tsmi)

rows=[]
for _, r in d.iterrows():
    a,b = info(r["t_smiles"]), info(r["i_smiles"])
    rows.append(dict(mid=r["mid"], ship=r["ship"],
        t_formula_rdkit=a.get("formula"), i_formula_rdkit=b.get("formula"),
        t_formula_row=r["t_formula"], i_formula_row=r["i_formula"],
        t_rad=a.get("nrad"), i_rad=b.get("nrad"), t_chg=a.get("chg"), i_chg=b.get("chg"),
        key_equal=int(a.get("inchikey")==b.get("inchikey")),
        inchi_equal=int(a.get("inchi")==b.get("inchi")),
        taut_equal=int(a.get("taut")==b.get("taut")),
        key14_row_t=r["t_key"], key14_row_i=r["i_key"],
        key14_rdkit_t=str(a.get("inchikey"))[:14], key14_rdkit_i=str(b.get("inchikey"))[:14],
        row_key_match=int(str(a.get("inchikey"))[:14]==r["t_key"] and str(b.get("inchikey"))[:14]==r["i_key"])))
x = pd.DataFrame(rows)
print("radicals per side:", x.t_rad.value_counts().to_dict(), x.i_rad.value_counts().to_dict())
print("charged:", x.t_chg.value_counts().to_dict(), x.i_chg.value_counts().to_dict())
print("key_equal", int(x.key_equal.sum()), "inchi_equal", int(x.inchi_equal.sum()), "taut_equal", int(x.taut_equal.sum()))
print("rdkit formula != row formula (t):", int((x.t_formula_rdkit!=x.t_formula_row).sum()),
      "(i):", int((x.i_formula_rdkit!=x.i_formula_row).sum()))
print("row key14 != rdkit key14 (t):", int((x.key14_rdkit_t!=x.key14_row_t).sum()),
      "(i):", int((x.key14_rdkit_i!=x.key14_row_i).sum()))
print("\n-- rows with radicals or identity anomalies")
print(x[(x.t_rad>0)|(x.i_rad>0)|(x.key_equal==1)|(x.inchi_equal==1)|(x.taut_equal==1)|
        (x.t_formula_rdkit!=x.t_formula_row)|(x.i_formula_rdkit!=x.i_formula_row)].to_string())
x.to_csv(W/"iso75_chemcheck.csv", index=False)
