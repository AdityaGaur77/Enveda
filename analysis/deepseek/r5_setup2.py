import pandas as pd
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
bad = set(l.strip().split()[0] for l in open(W + "r5_leak_bad.txt") if l.strip())
for name, d in (("all200", q), ("clean161", q[~q.key.isin(bad)])):
    print(name, len(d))
    print("  inst", d.instrument.value_counts().to_dict())
    print("  adduct", d.adduct.value_counts().to_dict())
    qtof = d.instrument.str.contains("TOF|qTof|QTOF", case=False, regex=True).sum()
    print("  qtof-ish", int(qtof))
s = pd.read_parquet(W + "r5_spectra.parquet")
sc = s[~s.key.isin(bad)]
print("clean spectra", len(sc), sc.instrument.value_counts().to_dict(), sc.adduct.value_counts().to_dict())
