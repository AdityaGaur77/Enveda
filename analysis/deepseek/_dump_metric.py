import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
for p in (r'C:\Users\adity\Downloads\Enveda\ref_notebooks\metric\casmi-mean-reciprocal-rank.ipynb',
          r'C:\Users\adity\Downloads\Enveda\ref_notebooks\metric_now\casmi-mean-reciprocal-rank.ipynb'):
    print("=" * 90)
    print("METRIC NOTEBOOK:", p)
    nb = json.load(open(p, encoding='utf-8'))
    for i, cell in enumerate(nb.get('cells', [])):
        src = ''.join(cell.get('source', []))
        print(f"\n----- cell {i} [{cell.get('cell_type')}] -----")
        print(src[:4000])
