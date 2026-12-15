# AN_LBMAP — structure audit: which rows are real, which are scaffold
import os, hashlib
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
files = {
    "nn480-v2np": r"work\klogs\casmi26-nn480-v2np\submission.csv",
    "nn480-ctrl": r"kaggle\nn480-ctrl\out\submission.csv",
    "baseline0465": r"kaggle\nn480-ctrl\out\submission_baseline0465.csv",
    "reference-ctrl": r"kaggle\nn480-ctrl\out\submission_reference.csv",
    "public0466-ctrl": r"kaggle\nn480-ctrl\out\submission_public0466.csv",
    "v29-cpu": r"work\out_base_v29\submission.csv",
    "v52-frag10": r"work\sub_casmi26-v52-frag10\submission.csv",
    "phys-smoke": r"work\phys_smoke\submission.csv",
}
data = {}
for k, rel in files.items():
    df = pd.read_csv(os.path.join(ROOT, rel))
    df.columns = ["molecule_id", "smiles"]
    data[k] = df.set_index("molecule_id")["smiles"].astype(str).to_dict()

# a row is "scaffold" if its first 9 entries are the CO;CCO;CCCO... alphabet
def is_scaffold(s):
    head = [c.strip() for c in s.split(";")][:9]
    alpha = ["CO", "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCCCCCCO", "CCCCCCCCO", "CCCCCCCCO"]
    return head[:5] == alpha[:5]

for k, d in data.items():
    n_scaf = sum(1 for s in d.values() if is_scaffold(s))
    print(f"{k:16s} scaffold_rows={n_scaf}/400")

# which mids are non-scaffold in each
nonscaf = {k: {m for m, s in d.items() if not is_scaffold(s)} for k, d in data.items()}
for k, s in nonscaf.items():
    print(k, "real rows:", len(s))
common = set.intersection(*nonscaf.values())
union = set.union(*nonscaf.values())
print("common real mids:", len(common), "union:", len(union))

# for the scaffold rows, are the bytes identical across files?
m0 = [m for m in data["nn480-v2np"] if is_scaffold(data["nn480-v2np"][m])][0]
vals = {k: hashlib.md5(data[k][m0].encode()).hexdigest()[:8] for k in data}
print("scaffold row md5 per file:", vals)

# what do the real 12 look like in two files: identical?
diff_rows = [m for m in common if data["nn480-v2np"][m] != data["nn480-ctrl"][m]]
print("within common real mids, v2np vs ctrl differ on:", len(diff_rows))
