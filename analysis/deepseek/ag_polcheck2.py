import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
truth = {}
for k in (0, 1, 2):
    st = pd.read_csv(R / f"work/out_v69-fair{k}/sim_truth.csv")
    for m in st.mid.astype(str):
        truth[m] = k
print("judge mids", len(truth))
rows = []
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet",
                        columns=["molecule_id", "ionization_mode", "adduct"])
    t["molecule_id"] = t.molecule_id.astype(str)
    t = t[t.molecule_id.isin(truth)]
    rows.append(t)
t = pd.concat(rows, ignore_index=True)
t["mode"] = t.ionization_mode.astype(str).str.lower()
print("rows", len(t), "mols", t.molecule_id.nunique())
comp = t.groupby("molecule_id")["mode"].agg(lambda s: "+".join(sorted(set(s))))
print(comp.value_counts().to_string())
print("\nrecord types per mol:", t.groupby("molecule_id").size().describe().to_dict())
print("adduct by mol (mode):")
print(t.assign(ad=t.adduct.astype(str)).groupby("molecule_id")["ad"].agg(lambda s: s.mode().iloc[0]).value_counts().to_string())
