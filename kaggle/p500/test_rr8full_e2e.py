"""End-to-end test for the rr8full cell on real spectra and real structures.

Drives the cell exactly as the notebook does (`__name__ == '__main__'`), on the real data/test.parquet and the real
train.parquet, with candidate lists built from the real 710k pool: 25 same-formula structures per molecule with the
known truth planted at rank 6 (just outside the shipped group rail's reach when the leader has a different formula).

Checks: 400-row shape, ids and candidate sets preserved, 1-25 legal slots, no duplicates, backup written, the commit
path and the session-time guard leave the file byte-identical, and the audit never raises.
"""
import ast
import io
import json
import os
import shutil
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

HERE = r'C:\Users\adity\Downloads\Enveda\kaggle\p500'
NB = r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist-rr8full\casmi26-vt509-nist-rr8full.ipynb'
DATA = r'C:\Users\adity\Downloads\Enveda\data'
WORK = os.path.join(os.environ['TEMP'], 'rr8full_e2e')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')


def nb_payload(path):
    nb = json.load(open(path, encoding='utf8'))
    for c in nb['cells']:
        s = ''.join(c['source'])
        if '_RR8_MODEL_Z = ' not in s:
            continue
        tree = ast.parse(s)
        out = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('_RR8_FEATURES', '_RR8_OVERLAY', '_RR8_MODEL_Z'):
                    out[node.targets[0].id] = ast.literal_eval(node.value)
        assert len(out) == 3, out.keys()
        return out
    raise SystemExit('cell 26 not found')


def build_lists(nmols):
    tr = pd.read_parquet(os.path.join(DATA, 'train.parquet'), columns=['inchikey14', 'normalized_smiles'])
    t = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet')
    t = t.drop_duplicates('molecule_id').head(nmols)
    pool = pd.read_parquet(r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet',
                           columns=['ik14', 'smiles', 'formula', 'mass'])
    rows, planted = [], {}
    for r in t.itertuples(index=False):
        smi = str(tr.iloc[int(r.row)].normalized_smiles)
        m = Chem.MolFromSmiles(smi)
        f = rdMolDescriptors.CalcMolFormula(m)
        mass = rdMolDescriptors.CalcExactMolWt(m)
        sub = pool[(pool.formula == f) & ((pool.mass - mass).abs() <= mass * 10e-6)]
        sub = sub[sub.ik14.astype(str).str[:14] != str(r.inchikey14)[:14]]
        dec = list(dict.fromkeys(sub.smiles.astype(str).tolist()))[:24]
        if len(dec) < 24:
            continue
        lst = dec[:5] + [smi] + dec[5:]
        rows.append((str(r.molecule_id), ';'.join(lst)))
        planted[str(r.molecule_id)] = smi
    return rows, planted


payload = nb_payload(NB)
rows, planted = build_lists(N)
os.makedirs(WORK, exist_ok=True)
shutil.copyfile(r'C:\Users\adity\AppData\Local\Temp\opencode\kout\formula\frag_rescore.py',
                os.path.join(WORK, 'frag_rescore.py'))
base = os.path.join(WORK, 'submission_seed.csv')
with open(base, 'w', encoding='utf-8', newline='') as fh:
    fh.write('molecule_id,smiles\n')
    for mid, smi in rows:
        assert ',' not in smi
        fh.write('%s,%s\n' % (mid, smi))
print('test input: %d molecules x 25 candidates' % len(rows))

CELL = open(os.path.join(HERE, 'rr8full_cell.py'), encoding='utf-8').read()


def run(rerun, pipeline_done, age_s, tag):
    shutil.copyfile(base, os.path.join(WORK, 'submission.csv'))
    for junk in ('rr8full_audit.json', 'submission_before_rr8full.csv'):
        try:
            os.remove(os.path.join(WORK, junk))
        except OSError:
            pass
    g = dict(payload)
    g.update({'__name__': '__main__', 'ROOT': WORK, 'INPUT': DATA, 'NB_T0': time.time() - age_s,
              'PIPELINE_DONE': pipeline_done, 'IS_RERUN': rerun, '__builtins__': __builtins__})
    t0 = time.time()
    exec(compile(CELL, 'rr8full_cell.py', 'exec'), g)
    dt = time.time() - t0
    after = open(os.path.join(WORK, 'submission.csv'), 'rb').read()
    try:
        aud = json.load(open(os.path.join(WORK, 'rr8full_audit.json'), encoding='utf-8'))
    except OSError:
        aud = g.get('_rf_audit') or {}
    print('  %-28s %6.1fs  status=%s  %s' % (tag, dt, aud.get('status'), json.dumps(
        {k: aud[k] for k in ('reranked', 'changed', 'top1_changed', 'candidates', 'timed_out', 'is_rerun')
         if k in aud})))
    return after, aud


print('\n== 1. rerun with a pipeline answer')
after, aud = run(True, True, 600, 'rerun + pipeline')
assert aud['status'].startswith('applied'), aud
assert aud.get('candidates', 0) > 0 and aud.get('reranked', 0) > 0, aud
lines = after.decode('utf-8').splitlines()
assert lines[0] == 'molecule_id,smiles' and len(lines) == len(rows) + 1
seen = {}
for line in lines[1:]:
    mid, _, joined = line.partition(',')
    lst = [s for s in joined.split(';') if s]
    seen[mid] = lst
    assert 1 <= len(lst) <= 25 and len(set(lst)) == len(lst), (mid, len(lst))
assert list(seen) == [m for m, _ in rows]
orig = {m: s.split(';') for m, s in rows}
assert all(set(seen[m]) == set(orig[m]) for m in seen), 'candidate set changed'
assert os.path.isfile(os.path.join(WORK, 'submission_before_rr8full.csv'))
moved = sum(1 for m in seen if seen[m] != orig[m])
top1 = sum(1 for m in seen if seen[m][0] != orig[m][0])
print('  lists changed %d/%d | top-1 changed %d | candidates %d' % (moved, len(seen), top1, aud['candidates']))
hits = [m for m in seen if planted[m] in seen[m]]
promoted = [m for m in hits if seen[m].index(planted[m]) < orig[m].index(planted[m])]
print('  planted truths still present %d/%d | promoted %d' % (len(hits), len(seen), len(promoted)))

print('\n== 2. rerun without a pipeline answer (fast commit)')
b, aud2 = run(True, False, 600, 'rerun, no pipeline')
assert aud2['status'].startswith('pipeline not done') and b == open(base, 'rb').read(), aud2
print('\n== 3. commit path')
b, aud3 = run(False, False, 600, 'commit')
assert aud3['is_rerun'] is False and b == open(base, 'rb').read(), aud3
print('\n== 4. session time guard')
b, aud4 = run(True, True, 8.8 * 3600, 'rerun at 8.8h')
assert aud4['status'].startswith('session time guard') and b == open(base, 'rb').read(), aud4

print('\nRR8FULL E2E PASSED')
