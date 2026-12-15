import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
print("rdkit", rdkit.__version__)

TE = rdMolStandardize.TautomerEnumerator()

def raw14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None

def canon14(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        return None

path = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
pf = pq.ParquetFile(path)
print("row groups:", pf.metadata.num_row_groups, "| rows:", pf.metadata.num_rows)

# sample 2 row groups, unique normalized_smiles + stored raw inchikey14
pairs = {}
for rg in (0, 5):
    tbl = pf.read_row_group(rg, columns=['normalized_smiles', 'inchikey14']).to_pandas()
    for s, k in zip(tbl['normalized_smiles'], tbl['inchikey14']):
        if isinstance(s, str) and s and s != 'nan':
            pairs[s] = (k if isinstance(k, str) else '')
print("sampled unique smiles:", len(pairs))

smis = list(pairs.keys())[:40000]
n = len(smis)
raws, cans = [], []
for i, s in enumerate(smis):
    raws.append(raw14(s))
    cans.append(canon14(s))
    if (i + 1) % 8000 == 0:
        print(f"  {i+1}/{n}", flush=True)

# stats
ok = [(s, r, c) for s, r, c in zip(smis, raws, cans) if r and c]
n_ok = len(ok)
diff = sum(1 for _, r, c in ok if r != c)
print(f"\nparsed: {n_ok}/{n}")
print(f"raw != canonical (canonicalisation changes the first block): {diff}/{n_ok} = {diff/n_ok:.4%}")

# per stored-train-raw-key: does it differ from our recomputed raw key? (sanity of key type)
mismatch_stored = sum(1 for s, r, c in ok if pairs[s] and pairs[s] != r)
print(f"stored inchikey14 != recomputed raw ik14: {mismatch_stored}/{n_ok} = {mismatch_stored/n_ok:.4%}")

# collapse: distinct raw keys per canonical key
from collections import defaultdict
canon2raw = defaultdict(set)
for s, r, c in ok:
    canon2raw[c].add(r)
multi = {c: rs for c, rs in canon2raw.items() if len(rs) > 1}
print(f"distinct canonical keys: {len(canon2raw)}")
print(f"canonical keys holding >1 DISTINCT raw key: {len(multi)} = {len(multi)/len(canon2raw):.4%}")
extra = sum(len(rs) - 1 for rs in multi.values())
print(f"excess raw keys collapsed: {extra} over {len(canon2raw)} keys (mean {extra/len(canon2raw):.4f} per key)")

# examples of collapse
ex = list(multi.items())[:5]
for c, rs in ex:
    ex_smis = [s for s, r, _ in ok if r in rs][:4]
    print(f"  canon {c}: raw {sorted(rs)}  e.g. {ex_smis[:3]}")

out = {
    'rdkit': rdkit.__version__,
    'sampled_unique_smiles': n,
    'parsed': n_ok,
    'raw_ne_canon': diff, 'raw_ne_canon_share': diff / n_ok,
    'stored_ne_raw': mismatch_stored,
    'canonical_keys': len(canon2raw),
    'multi_raw_canon_keys': len(multi),
    'multi_raw_share': len(multi) / len(canon2raw),
    'excess_raw_collapsed': extra,
}
json.dump(out, open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\_taut_stats.json', 'w'), indent=1)
print("saved _taut_stats.json")
