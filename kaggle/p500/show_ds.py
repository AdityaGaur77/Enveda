import json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
m = json.load(open(r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist\kernel-metadata.json', encoding='utf8'))
for i, d in enumerate(m['dataset_sources']):
    print(i, d)
print('model_sources', m.get('model_sources'))
print('comp', m.get('competition_sources'))
