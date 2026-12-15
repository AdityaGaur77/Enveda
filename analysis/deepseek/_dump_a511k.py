import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
src = ''.join(nb['cells'][35]['source']).split('\n')
print(f"cell 35 L85-135:")
for j in range(84, 135):
    print(f"{j+1:4d}: {src[j][:170]}")
