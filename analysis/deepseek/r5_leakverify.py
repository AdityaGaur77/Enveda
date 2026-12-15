import pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
R = r"C:/Users/adity/Downloads/Enveda"
WORK = R + "/analysis/deepseek/work"
keys = [k.strip() for k in open(WORK + "/r5_leak_bad.txt") if k.strip()][:6]
q = pd.read_parquet(WORK + "/r5_queries2.parquet")
q0 = pd.read_parquet(WORK + "/r5_queries.parquet")[["key", "smiles"]]
t = pq.read_table(R + "/data/train.parquet", columns=["inchikey14", "normalized_smiles", "molecular_formula", "ms2_mzs"])
df = t.to_pandas()
sub = df[df.inchikey14.isin(set(q[q.key.isin(keys)].truth_skey.astype(str)))].drop_duplicates("inchikey14")
te = rdMolStandardize.TautomerEnumerator()
for k in keys:
    r = q[q.key == k].iloc[0]
    qsmi = str(q0[q0.key == k].smiles.iloc[0])
    row = sub[sub.inchikey14 == r.truth_skey]
    smi_t = str(row.normalized_smiles.iloc[0]) if len(row) else ""
    mt = Chem.MolFromSmiles(smi_t) if smi_t else None
    mq = Chem.MolFromSmiles(qsmi)
    print(k, "->", r.truth_skey, "| formulas", rdMolDescriptors.CalcMolFormula(mq) if mq else "-",
          rdMolDescriptors.CalcMolFormula(mt) if mt else "-")
    print("   train smiles:", smi_t[:140])
    print("   query smiles:", qsmi[:140])
    if mt is not None:
        print("   train canon key:", Chem.MolToInchiKey(te.Canonicalize(mt))[:14],
              " raw:", Chem.MolToInchiKey(mt)[:14], " n_train_spectra:", len(row))
    print("   query raw:", r.key, "canon:", r.truth_skey)
