import json

d = json.load(open(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/tta/eval.json'))
print(json.dumps(d['view_diag'], indent=1))
print('n_molecules', d['n_molecules'])
