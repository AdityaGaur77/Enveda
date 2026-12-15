import pandas as pd

OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3"
a = pd.read_csv(OUT + r"\reach_audit.csv")
print("bench molecules", len(a))
print("npar_vt == 0:", int((a.npar_vt == 0).sum()))
print("npar_vt_new == 0:", int((a.npar_vt_new == 0).sum()))
c3 = a[(a.mid.isin(a[a.npar_vt_new.notna()].mid)) & ((a.lib == "enveda-np-examples") | a.npar_vt_new.notna())]
print("lib counts", a.lib.value_counts().to_dict())
popnan = a[a.npar_vt_new.notna()]
print("by lib, npar_vt_new==0 share")
for lib, d in a.groupby("lib"):
    print(f"  {lib:22s} n={len(d):5d} miss={(d.npar_vt_new == 0).sum():4d} ({(d.npar_vt_new == 0).mean():.2%})")

t = pd.read_csv(OUT + r"\reach_twostep.csv")
print("\ntwo-step misses", len(t), "n_e2", t.n_e2.min(), t.n_e2.max())
print(t.to_string(index=False))
for n in (3.8, 0.8):
    miss = 400 * n / 100.0
    for credit in (0.13, 0.19):
        print(f"miss_rate={n}% -> {miss:.1f} molecules x {credit} credit / 400 = {miss * credit / 400:+.4f}")
