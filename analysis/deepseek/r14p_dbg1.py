import pandas as pd, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
pan = pd.read_csv(os.path.join(W,'r14p_panel_anat2.csv'))
print(pan.head(3).to_string())
print(pan.truth.head().tolist(), pan.truth.isna().sum())
pb=r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
mc=pd.read_parquet(os.path.join(pb,'main_candidates.parquet')); mc['molecule']=mc['molecule'].astype(str)
g=mc[(mc.scenario=='reference_in_other_libraries')&(mc.molecule=='AAWZDTNXLSGCEK')]
print(g.head(3).to_string())
print('is_truth sum', g.is_truth.sum(), 'candidate_key dtype', g.candidate_key.dtype)
print('truth key repr', repr(g[g.is_truth].candidate_key.iloc[0]))
print('pan row', pan[pan.qk=='AAWZDTNXLSGCEK'].head(2).to_string())
