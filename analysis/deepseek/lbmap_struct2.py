# AN_LBMAP — structure audit 2: where exactly do the lists differ
import os
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
files = {
    "nn480-v2np": r"work\klogs\casmi26-nn480-v2np\submission.csv",
    "nn480-ctrl": r"kaggle\nn480-ctrl\out\submission.csv",
    "baseline0465": r"kaggle\nn480-ctrl\out\submission_baseline0465.csv",
    "reference-ctrl": r"kaggle\nn480-ctrl\out\submission_reference.csv",
    "v29-cpu": r"work\out_base_v29\submission.csv",
    "v52-frag10": r"work\sub_casmi26-v52-frag10\submission.csv",
}
data = {}
for k, rel in files.items():
    df = pd.read_csv(os.path.join(ROOT, rel))
    df.columns = ["molecule_id", "smiles"]
    data[k] = df.set_index("molecule_id")["smiles"].astype(str).to_dict()

mids = sorted(data["nn480-v2np"])
diff_v2np_ctrl = [m for m in mids if data["nn480-v2np"][m] != data["nn480-ctrl"][m]]
print("v2np vs ctrl raw-diff mids:", len(diff_v2np_ctrl), diff_v2np_ctrl[:20])

diff_v2np_v29 = [m for m in mids if data["nn480-v2np"][m] != data["v29-cpu"][m]]
print("v2np vs v29 raw-diff mids:", len(diff_v2np_v29), diff_v2np_v29[:20])

# identical example
same = [m for m in mids if data["nn480-v2np"][m] == data["v29-cpu"][m]]
print("v2np == v29 on", len(same), "mids; example:", same[:3])
m = same[0]
print("\nshared row", m, ":\n  ", data["nn480-v2np"][m][:300])
print("\ndiffering row example", diff_v2np_v29[0], ":")
for k in ("nn480-v2np", "v29-cpu"):
    print(f"  {k}:\n   ", data[k][diff_v2np_v29[0]][:300])

# baseline0465 vs reference-ctrl: the 1-row diff
d = [m for m in mids if data["baseline0465"][m] != data["reference-ctrl"][m]]
print("\nbaseline0465 vs reference-ctrl diff mids:", d)
for m in d:
    a = [c.strip() for c in data["baseline0465"][m].split(";")]
    b = [c.strip() for c in data["reference-ctrl"][m].split(";")]
    print("mid", m, "lenA", len(a), "lenB", len(b))
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            print(f"  rank {i}: A={x[:50]}  B={y[:50]}")
    if len(a) != len(b):
        print("  tailA:", a[len(b):][:3], " tailB:", b[len(a):][:3])
