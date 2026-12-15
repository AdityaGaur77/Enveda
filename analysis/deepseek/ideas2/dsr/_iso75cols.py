import sys, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
d = pd.read_csv('analysis/deepseek/work/iso75_final.csv')
print(d.shape, list(d.columns))
print(d.head(3).to_string())
print(d.iloc[:, -4:].head(8).to_string())
