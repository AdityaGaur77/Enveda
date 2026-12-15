import pandas as pd, pyarrow.parquet as pq, sys, glob, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\adity\Downloads\Enveda\data"
te = pd.read_parquet(ROOT + r"\test.parquet", columns=["molecule_id", "spectrum_id"])
ss = pd.read_csv(ROOT + r"\sample_submission.csv")
print("sample_submission cols:", ss.columns.tolist(), "rows:", len(ss))
print(ss.head(3).to_string())
print("ss order == sorted(test molecule_id)?", list(ss.molecule_id) == sorted(te.molecule_id.unique()))
print("ss order == test.parquet first-appearance order?",
      list(ss.molecule_id)[:5], list(te.molecule_id.unique())[:5])

for d in ["analyticon", "selleck"]:
    p = os.path.join(ROOT, d)
    print("\n", d, os.listdir(p) if os.path.isdir(p) else "missing")
for f in glob.glob(os.path.join(ROOT, "*", "*.parquet")):
    try:
        sch = pq.read_schema(f)
        print("\n", os.path.relpath(f, ROOT), "->", sch.names[:12])
        t = pq.read_table(f, columns=[c for c in ("molecule_id", "spectrum_id", "inchikey14", "smiles") if c in sch.names])
        df = t.to_pandas()
        for c in df.columns:
            print("  ", c, df[c].astype(str).head(2).tolist(), "nunique", df[c].nunique())
    except Exception as e:
        print(f, "ERR", e)
