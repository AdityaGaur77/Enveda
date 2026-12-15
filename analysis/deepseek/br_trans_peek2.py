import pandas as pd
s = pd.read_csv('data/sample_submission.csv')
print(s.head().to_string())
print(s.shape)
print(s.columns.tolist())
