import pandas as pd

W = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work"
for f in ["big_depth_windows.parquet", "big_depth_tims_spectra.parquet", "big_depth_population.parquet"]:
    d = pd.read_parquet(f"{W}/{f}")
    print("=", f, d.shape)
    print(d.dtypes.to_string())
    print(d.head(2).to_string()[:1500])
    print()
