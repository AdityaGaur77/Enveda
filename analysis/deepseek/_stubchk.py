import sys, io, os, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
files = {
    'phys_e004': r'work\phys_smoke\submission_e004_control.csv',
    'phys_e006': r'work\phys_smoke\submission_e006_control.csv',
    'phys_prnrl': r'work\phys_smoke\submission_pre_neural.csv',
    'mist_cell': r'work\mist_cell_test\submission.csv',
    'mist_pre': r'work\mist_cell_test\submission_pre_mist.csv',
}
for n, p in files.items():
    d = pd.read_csv(os.path.join(R, p), dtype=str, keep_default_na=False)
    eth = sum(1 for s in d.smiles if s.strip() == 'CCO')
    print('%-10s rows=%d uniq=%d ethanol=%d' % (n, len(d), d.smiles.nunique(), eth))
