import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\ref_notebooks\metric_now\casmi-mean-reciprocal-rank.ipynb'
nb = json.load(open(p, encoding='utf-8'))
print("num cells:", len(nb['cells']))
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    print(f"\n===== cell {i} [{cell.get('cell_type')}] ({len(src)} chars) =====")
    # print cells that mention canonical_ik14s or canonicalize fully; others truncated
    if 'canonical_ik14s_all' in src or 'canonicalize_smiles_to_ik14' in src or 'def score' in src:
        print(src)
    else:
        print(src[:1200])
