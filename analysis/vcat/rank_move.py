"""What does each vcat mode do to the known annotation on the 400-molecule stand-in?

For every molecule: rank of the stand-in annotation (InChIKey14) in the incumbent list vs the vcat list.
The stand-in annotation is a real enveda-180 structure, so this measures the *displacement cost* of the
insertion rule exactly, without needing a score.
"""
import os
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'
OUT = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out'
CACHE_P = r'C:\Users\adity\AppData\Local\Temp\opencode\ik_cache.csv'

truth = pd.read_parquet(TRUTH).groupby('molecule_id')['inchikey14'].agg(lambda s: set(s))
print('molecules with annotation', len(truth), '| multi-structure', sum(len(v) > 1 for v in truth.to_list()))

cache = {}
if os.path.exists(CACHE_P):
    c = pd.read_csv(CACHE_P)
    cache = dict(zip(c.smiles, c.ik14))


def ik(s):
    v = cache.get(s)
    if v is not None and isinstance(v, str):
        return v
    try:
        m = Chem.MolFromSmiles(s)
        v = Chem.MolToInchiKey(m).split('-')[0] if m is not None else ''
    except Exception:
        v = ''
    cache[s] = v
    return v


def ranks(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for mid, smi in df.itertuples(index=False):
        want = truth.get(mid) or set()
        keys = [ik(s) for s in smi.split(';') if s]
        pos = [i + 1 for i, k in enumerate(keys) if k in want]
        out[mid] = (min(pos) if pos else 0, len(keys))
    return out


rows = []
for name in sorted(os.listdir(OUT)):
    d = os.path.join(OUT, name)
    pre, post = os.path.join(d, 'submission_pre_vcat.csv'), os.path.join(d, 'submission.csv')
    if not (os.path.exists(pre) and os.path.exists(post)):
        print(name, 'incomplete:', os.listdir(d) if os.path.isdir(d) else 'missing')
        continue
    a, b = ranks(pre), ranks(post)
    n = len(a)
    r1a = sum(1 for v in a.values() if v[0] == 1)
    r1b = sum(1 for v in b.values() if v[0] == 1)
    t29a = sum(1 for v in a.values() if 2 <= v[0] <= 9)
    t29b = sum(1 for v in b.values() if 2 <= v[0] <= 9)
    in25a = sum(1 for v in a.values() if v[0] > 0)
    in25b = sum(1 for v in b.values() if v[0] > 0)
    lost = sum(1 for m in a if a[m][0] and not b[m][0])
    gained = sum(1 for m in a if not a[m][0] and b[m][0])
    better = sum(1 for m in a if b[m][0] and (a[m][0] == 0 or b[m][0] < a[m][0]))
    worse = sum(1 for m in a if a[m][0] and (b[m][0] == 0 or b[m][0] > a[m][0]))
    rows.append(dict(mode=name, n=n, rank1_pre=r1a, rank1_post=r1b, ann_in_2_9_pre=t29a, ann_in_2_9_post=t29b,
                     ann_in25_pre=in25a, ann_in25_post=in25b, newly_out=lost, newly_in=gained,
                     improved=better, worsened=worse))
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).to_string(index=False))
c = pd.DataFrame(sorted(cache.items()), columns=['smiles', 'ik14'])
c.to_csv(CACHE_P, index=False)
