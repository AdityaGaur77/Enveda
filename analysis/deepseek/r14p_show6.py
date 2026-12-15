import pandas as pd, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
pan = pd.read_csv(os.path.join(W, 'r14p_panel_anat2.csv'))
print(pan.shape, list(pan.columns))
print(pan.head(5).to_string())
print('\ntruth non-null', pan.truth.notna().sum(), 'of', len(pan))
print(pan.truth.dropna().head(5).tolist())
print('\nscenario counts', pan.scenario.value_counts().to_dict())
