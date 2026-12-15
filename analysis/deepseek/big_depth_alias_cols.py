import pandas as pd

d = pd.read_csv(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\big_depth_alias_keys.csv")
print(d.columns.tolist())
print(d.head(3).to_string())
