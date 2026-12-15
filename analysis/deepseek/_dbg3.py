import sys, io, os, pandas as pd, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
R = r'C:\Users\adity\Downloads\Enveda'
tr = pd.read_parquet(R + r'\work\validation_intel\visible_test_truth.parquet')
want = tr.groupby('molecule_id')['inchikey14'].agg(lambda s: set(map(str, s)))
for name, p in [('v29', r'work\out_base_v29\submission.csv'),
                ('v52frag10', r'work\sub_casmi26-v52-frag10\submission.csv')]:
    sub = pd.read_csv(os.path.join(R, p), dtype=str, keep_default_na=False)
    print('==', name, sub.shape, 'uniq mids', sub.molecule_id.nunique())
    cnt = collections.Counter()
    fails = []
    for mid, smi in sub.itertuples(index=False):
        w = want.get(mid) or set()
        keys = []
        for s in smi.split(';'):
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            keys.append(Chem.MolToInchiKey(m).split('-')[0] if m is not None else '')
        pos = [i + 1 for i, k in enumerate(keys) if k in w]
        r = pos[0] if pos else 0
        cnt[r] += 1
        if r == 0 and len(fails) < 6:
            fails.append((mid, sorted(w), keys[:3], len(keys)))
    print('rank histogram', dict(sorted(cnt.items())))
    for f in fails:
        print('   miss', f)
