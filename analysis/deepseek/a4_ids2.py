import pyarrow.parquet as pq, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
f = r"C:\Users\adity\Downloads\Enveda\data\enveda-180-filtered.parquet"
sch = pq.read_schema(f)
print("enveda-180 cols:", sch.names)
t = pq.read_table(f, columns=[c for c in sch.names if c in ("molecule_id", "spectrum_id", "inchikey", "inchikey14", "smiles", "normalized_smiles", "adduct", "instrument_type")])
df = t.to_pandas()
print(len(df), "rows")
for c in df.columns:
    u = df[c].astype(str).unique()[:3]
    print(" ", c, u.tolist()[:3], "nunique", df[c].nunique())
