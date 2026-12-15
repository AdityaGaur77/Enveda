import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
for p in [r'C:\Users\adity\AppData\Local\Temp\opencode\ik_cache.csv']:
    print(p, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else '')
try:
    from rdkit import Chem
    print('rdkit ok', Chem.MolToInchiKey(Chem.MolFromSmiles('CCO')))
except Exception as e:
    print('rdkit fail', e)
