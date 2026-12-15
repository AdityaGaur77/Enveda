import json
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
src8 = ''.join(nb['cells'][8]['source'])
src10 = ''.join(nb['cells'][10]['source'])
i = src8.find("MODULES['ranking.py']")
print('=== ranking.py (cell 8) ===')
print(src8[i:i + 2500])
j = src10.find("MODULES['consensus.py']")
print('=== consensus.py (cell 10) ===')
print(src10[j:j + 3000])
