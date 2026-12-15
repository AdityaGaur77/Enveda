import json, re, os
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
src = ''.join(nb['cells'][7]['source'])
# the pinned sources cell assigns MODULES[...] = '...' ; find the neural_scores entry
i = src.find("MODULES['neural_scores.py']")
print(src[i:i + 6000])
