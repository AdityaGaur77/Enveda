# AUDIT ITEM 1 (analog.md): recompute the competition metric key exactly as the metric does
# (MolFromSmiles -> RemoveStereochemistry -> TautomerEnumerator().Canonicalize -> InChIKey[:14];
# the notebook's own structure() recipe) for truth vs each retained neighbour, and test the
# same-compound channels the author did not check:
#   - metric-key(truth train SMILES) vs the competition label key (pop.key) and sanpier_key
#   - metric-key(neighbour) == metric-key(truth) / label key / sanpier key   (live leaks)
#   - skey() failures (empty key -> neighbour never re-key-excluded)
#   - salts / counter-ions (largest-fragment rekey), multi-component SMILES, isotope labels
import sys
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
W = ROOT / 'analysis/deepseek/work'
out = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    out.append(s)
    print(s, flush=True)


ISO = ('[13C', '[14C', '[15N', '[18O', '[17O', '[2H', '[D]', '[34S', '[37Cl', '[81Br', '[33S')


def mkey(smiles):
    """The competition metric key, exactly the notebook's structure() recipe. Returns (key|None, reason)."""
    try:
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None, 'parse'
        Chem.RemoveStereochemistry(m)
        m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
        k = Chem.MolToInchiKey(m)
        if not k or len(k) < 14:
            return None, 'no-inchikey'
        return k[:14], ''
    except Exception as e:
        return None, f'exc:{type(e).__name__}'


def frag_key(smiles):
    """Largest-fragment (salt-stripped) metric key."""
    try:
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        if '.' in str(smiles):
            parts = sorted(Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True), key=lambda x: -x.GetNumHeavyAtoms())
            m = parts[0]
        Chem.RemoveStereochemistry(m)
        m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
        k = Chem.MolToInchiKey(m)
        return k[:14] if k and len(k) >= 14 else None
    except Exception:
        return None


t0 = time.time()
pop = pd.read_parquet(W / 'big_depth_population.parquet')
nb = pd.read_parquet(W / 'analog_neighbors.parquet')
tr = pd.read_parquet(ROOT / 'data/train.parquet', columns=['inchikey14', 'normalized_smiles'])
tm = {}
for k, s in zip(tr.inchikey14.astype(str), tr.normalized_smiles.astype(str)):
    tm.setdefault(k, s)
p(f'population {len(pop)}, retained neighbours {len(nb)} ({nb.smiles.nunique()} unique structures), '
  f'train keys {len(tm)}  [{time.time()-t0:.0f}s]')

# ---- truths: metric key of the train SMILES vs label key vs sanpier key
p('\n== truths ==')
t_mkey, t_frag, mismatch = {}, {}, []
for r in pop.itertuples(index=False):
    k, san, lab = str(r.key), str(r.sanpier_key), str(r.key)
    s = tm.get(k)
    if s is None:
        mismatch.append((k, 'no train smiles'))
        continue
    mk, why = mkey(s)
    t_mkey[k] = mk
    t_frag[k] = frag_key(s)
    if mk is None:
        mismatch.append((k, f'mkey fail ({why})'))
    elif mk != lab:
        mismatch.append((k, f'mkey(train smi) {mk} != label {lab}'))
    if mk is not None and mk != san:
        mismatch.append((k, f'mkey(train smi) {mk} != sanpier_key {san}'))
p(f'truths with metric-key(train SMILES) == label raw InChIKey14 == sanpier_key: '
  f'{sum(1 for r in pop.itertuples(index=False) if t_mkey.get(str(r.key)) == str(r.sanpier_key) == str(r.key))} / {len(pop)}')
for b in mismatch[:10]:
    p('  ', b)
p('mismatches:', len(mismatch))

# ---- neighbours: metric keys, parallel
uniq = sorted(nb.smiles.astype(str).unique())
p(f'\ncomputing metric keys for {len(uniq)} unique neighbour structures...')


def job(smis):
    return [(s,) + mkey(s) + (frag_key(s), str(s)) for s in smis]


def main(t0, pop, nb, tm, uniq, t_mkey, t_frag, mismatch):
    CH = 400
    chunks = [uniq[i:i + CH] for i in range(0, len(uniq), CH)]
    with Pool(8) as pool:
        res = [r for sub in pool.map(job, chunks) for r in sub]
mk_of, fk_of = {}, {}
for mk, why, fk, s in [(r[1], r[2], r[3], r[4]) for r in res]:
    mk_of[s] = (mk, why)
    fk_of[s] = fk
p(f'done [{time.time()-t0:.0f}s]; key failures: {sum(1 for v in mk_of.values() if v[0] is None)} '
  f'({sorted({v[1] for v in mk_of.values() if v[0] is None})})')

nb['mkey'] = nb.smiles.astype(str).map(lambda s: mk_of[s][0])
nb['mfail'] = nb.smiles.astype(str).map(lambda s: mk_of[s][1])
nb['fragkey'] = nb.smiles.astype(str).map(fk_of)
nb['multi'] = nb.smiles.astype(str).str.contains(r'\.', regex=True)
nb['iso'] = nb.smiles.astype(str).map(lambda s: any(t in s for t in ISO))

truth_of = dict(zip(pop.key.astype(str), pop.sanpier_key.astype(str)))
tmkey_of = {k: v for k, v in t_mkey.items()}
tfrag_of = t_frag

leaks = nb[nb.mkey.notna() & nb.apply(lambda r: r.mkey == tmkey_of.get(str(r.key)), axis=1)]
leaks_lab = nb[nb.mkey.notna() & nb.apply(lambda r: r.mkey == str(r.key), axis=1)]
leaks_san = nb[nb.mkey.notna() & (nb.mkey == nb.sanpier_key)]
frag_leaks = nb[nb.fragkey.notna() & nb.apply(lambda r: r.fragkey == tfrag_of.get(str(r.key)), axis=1)]
p(f'\n== retained neighbours that are the SAME COMPOUND as the truth under the metric key: {len(leaks)} ==')
p(f'   metric-key == competition label key:                        {len(leaks_lab)}')
p(f'   metric-key == sanpier exclusion key:                        {len(leaks_san)}')
p(f'   largest-fragment key == truth largest-fragment key:         {len(frag_leaks)}  (salt/counter-ion twins; '
  f'NOT metric-correct unless the label is the salt)')
p(f'   multi-component neighbour SMILES: {int(nb.multi.sum())}   isotope-labelled: {int(nb.iso.sum())}   '
  f'mkey failures: {int(nb.mkey.isna().sum())} rows / {sum(1 for v in mk_of.values() if v[0] is None)} unique')
if len(frag_leaks):
    p('   frag-twin examples:')
    for r in frag_leaks.head(6).itertuples(index=False):
        p(f'     truth {r.key} T={r.prank} cos={r.modcos:.3f}  nb={r.smiles[:90]}')
if len(leaks):
    p('   METRIC-KEY LEAK rows:')
    for r in leaks.head(20).itertuples(index=False):
        p(f'     truth {r.key} prank={r.prank} modcos={r.modcos:.3f}  nb={r.smiles[:90]}')

# how many neighbours did the original exclusion actually drop via the re-key (context)?
p('\ncontext: neighbours per query after exclusion (prank 1..60):', int(nb.groupby("key").size().mean()))

(W / 'aa1_metric_key.txt').write_text('\n'.join(out), encoding='utf-8')
p(f'\nsaved {W / "aa1_metric_key.txt"}  [{time.time()-t0:.0f}s]')
