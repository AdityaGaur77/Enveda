import pandas as pd
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
targets = ["m_s012ac", "m_s012bd", "m_s036d8"]
files = ["work/genrank/cands_test.parquet", "work/genrank/funnel_mol_test.parquet",
         "work/poolch_test/test10.parquet", "work/data_eda/test_peakstats.parquet",
         "work/glacier_ft_data2/magma_test.parquet", "work/msgpt/sim0_test.parquet"]
for f in files:
    p = R / f
    try:
        t = pd.read_parquet(p)
    except Exception as e:
        print(f, "ERR", e); continue
    hits = []
    for c in t.columns:
        if t[c].dtype == object:
            try:
                if t[c].astype(str).str.startswith("m_s").any():
                    hits.append(c)
            except Exception:
                pass
    print(f, t.shape, "id-ish cols:", hits[:6])
    for c in t.columns[:4]:
        print("   ", c, t[c].astype(str).head(2).tolist())
