"""AN_FREE: count 'free' slots in a submission = edits that can never lower MRR@25.
(a) lists shorter than 25, (b) entries whose metric key (RDKit taut-canon InChIKey14, no stereo) repeats an earlier entry,
(c) entries RDKit cannot parse. usage: python analysis/deepseek/an_free.py <submission.csv>"""
import sys, collections, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()
def mkey(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try: m = TE.Canonicalize(m)
    except Exception: pass
    return Chem.MolToInchiKey(m)[:14] or None
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
short = dup = bad = 0; dup_before_r1 = 0; lens = collections.Counter(); ex = []
for mid, x in zip(d.molecule_id, d.smiles):
    L = [t for t in x.split(';') if t][:25]; lens[len(L)] += 1
    short += max(0, 25 - len(L)); seen = set()
    for i, s in enumerate(L):
        k = mkey(s)
        if k is None: bad += 1; continue
        if k in seen:
            dup += 1
            if len(ex) < 5: ex.append((mid, i + 1, s[:60]))
        seen.add(k)
print('lists', len(d), 'len hist', dict(sorted(lens.items())[:5]), '... free slots: short', short, 'dup', dup, 'unparseable', bad)
print('dup examples', ex)
