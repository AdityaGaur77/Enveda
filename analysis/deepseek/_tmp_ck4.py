import os
base=r'C:\Users\adity\Downloads\Enveda\ext\jnliang__casmi26-scorers-training-code'
for fn in ['train_v10_fwdfrag.py','train_v9_fwdfrag.py','train_v11_isomer_crossphys.py','train_v7_crossphys.py']:
    p=os.path.join(base,fn)
    txt=open(p,encoding='utf-8',errors='ignore').read()
    for needle in ['timnp_cv500_meta','cv_train_mask','train_exclude_mask','full_refit','is_full_refit','best_validation','final_']:
        if needle.lower() in txt.lower():
            # count
            c=txt.lower().count(needle.lower())
            print(fn,'has',needle,c)
    print()
