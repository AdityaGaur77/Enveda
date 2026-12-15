import json, re, os
ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
nb = json.load(open(NB, encoding='utf-8'))
src = nb['cells'][28]['source']
if isinstance(src, list):
    src = ''.join(src)
i = src.index('sub = pd.read_csv(sub_path')
print(src[i:i+9000])
