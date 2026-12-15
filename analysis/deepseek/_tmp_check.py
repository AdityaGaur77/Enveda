import os
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
for fn in ['r5_pool_cands_tims.parquet','r5_pool_stats_tims.json','r8_tims_queries.parquet','r8_tims_spectra.parquet','r8_tims_scores_300.pkl']:
    pp=os.path.join(p,fn); print(fn, os.path.exists(pp), os.path.getsize(pp) if os.path.exists(pp) else 0)
# check patched score script
s=open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r8_score_tims.py').read()
print('best_validation_crossphys' in s)
print('v7_g_xinst_best' in s)
print('final_crossphys' in s)
print('spectra arg' in s.lower() or "a.spectra" in s)
